import itertools
from tinygrad.dtype import dtypes
from tinygrad.codegen.opt import Opt, OptOps, KernelOptError
from tinygrad.codegen.late.cta_smem import cta_smem_supported
from tinygrad.helpers import GGUF_Q8_SCHEDULE
from tinygrad.helpers import W3A, MV_MAX_BATCH, MV_REUSE, getenv, DEBUG, prod, dedup, TC_OPT, TC_SELECT, TC_MIN_GLOBALS, USE_TC, IMAGE
from tinygrad.helpers import TC_CTA_SMEM, TC_CTA_KUP, TC_CTA_TILE, TC_CTA_GUARD
from tinygrad.uop.ops import Ops, GroupOp, UOp, resolve, AxisType
from tinygrad.codegen.late.coalesce import image_valid_dims
from tinygrad.codegen.opt.postrange import Scheduler

# O17 explicit/auto tile table: (up_m, up_n, lo_m, lo_n, min_ctas_a100, min_ctas_l4)
# After TC (N=8, M=16, K=16): BM = 16*up_m*lo_m, BN = 8*up_n*lo_n, threads = 32*lo_m*lo_n
_O17_TILE_MAP: dict[str, tuple[int, int, int, int]] = {
  "128x256_8w": (4, 8, 2, 4), "256x128_8w": (4, 8, 4, 2),
  "128x128_4w": (4, 8, 2, 2), "128x128_8w": (4, 4, 2, 4),
  "64x128_4w":  (2, 8, 2, 2), "128x64_4w":  (4, 4, 2, 2),
  "64x64_4w":   (2, 4, 2, 2), "128x32_2w":  (4, 4, 2, 1),
}

def _try_cta_tile(k:Scheduler, tc_rngs:list[UOp], ku:int, um:int, un:int, lm:int, ln:int) -> Scheduler|None:
  tk, rngs = k.copy(), list(tc_rngs)
  try:
    up, lo = AxisType.UPCAST, AxisType.LOCAL
    for idx, size, atype in ((2, ku, up), (1, um, up), (0, un, up), (1, lm, lo), (0, ln, lo)):
      if size == 1: continue
      if rngs[idx].src[0].divides(size) is None: raise KernelOptError(f"{size} does not divide axis")
      rngs[idx] = tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(rngs[idx]), (size, atype)))[0]
  except KernelOptError: return None
  return tk

def _cta_smem_tiles(k:Scheduler, tc_rngs:list[UOp]) -> Scheduler|None:
  ku = TC_CTA_KUP.value  # K upcast: 2 -> K tile 32 per barrier, 1 -> K tile 16 (no partial-sum adds)
  if TC_CTA_SMEM.value < 3:
    # O15 exact tile picker (byte-identical)
    best = None
    for ln in (4, 2, 1):
      if (tk:=_try_cta_tile(k, tc_rngs, ku, 4, 4, 2, ln)) is None: continue
      best = tk
      if resolve(prod(tk.full_shape[i] for i in tk.axes_of(AxisType.GLOBAL)) >= 128, False): break
    # TC_CTA_GUARD >= 5: launch the smaller CTA grid dim fastest (the last global is blockIdx.x), so the CTAs in flight share the tiles of the
    # larger operand (the weight of a wide projection) through L2 instead of each streaming them from DRAM again
    if best is not None and TC_CTA_GUARD.value >= 5 and len(g:=best.axes_of(AxisType.GLOBAL)) == 2 and \
       resolve(best.full_shape[g[1]] > best.full_shape[g[0]], False):
      try: best.apply_opt(Opt(OptOps.SWAP, g[0], g[1]))
      except KernelOptError: pass
    return best
  # O17: 64x64 warp-tile multi-stage CTA tiles (4x8 MMAs = 4:1 MMA-to-ldmatrix.x4 ratio), wave-aware across A100 (108 SMs) and L4 (58 SMs)
  if (ov:=TC_CTA_TILE.value) and ov in _O17_TILE_MAP:
    if (tk:=_try_cta_tile(k, tc_rngs, ku, *_O17_TILE_MAP[ov])) is not None: return tk
  is_l4 = getattr(k.ren.target, "arch", "") == "sm_89"
  n_sm = 58 if is_l4 else 108
  # 128x128_4w runs 2 CTAs/SM (8 warps/SM, 64x64 warp tile); require >=3*n_sm (1.5 full 2-CTA waves) so small-M/2048^3
  # drop to 64x128_4w (eliminating tail-wave under-occupancy while 64x128 auto-selects KG=4/BK64 full-cache-line rows).
  cands = [
    (4, 8, 2, 2, 3 * n_sm),   # 128x128 (4w, 64x64 warp, 2 CTAs/SM)
    (2, 8, 2, 2, n_sm),       # 64x128  (4w, 32x64 warp, >=2 CTAs/SM)
    (4, 4, 2, 2, n_sm),       # 128x64  (4w, 64x32 warp)
    (2, 4, 2, 2, 1),          # 64x64   (4w, 32x32 warp)
    (4, 4, 2, 1, 1),          # 128x32  (2w)
  ]
  best = None
  for um, un, lm, ln, min_g in cands:
    if (tk:=_try_cta_tile(k, tc_rngs, ku, um, un, lm, ln)) is None: continue
    best = tk
    if resolve(prod(tk.full_shape[i] for i in tk.axes_of(AxisType.GLOBAL)) >= min_g, False): break
  return best

def hand_coded_optimizations(k:Scheduler) -> Scheduler:
  # first try the tensor cores
  """ Attempts to apply a tensor core optimization to the kernel. If one exists and applies properly, return true, otherwise return false.
  Tensor cores are optimized instructions that matrix multiply-accumulate across a wave of threads: D(M, N) = A(M, K) * B(K, N) + C(M, N).

  ContextVars:
  USE_TC -- controls how tensor cores are applied (default 1)
    0: will disable any tensor core matching
    1: enable tensor cores
    2: apply tensor core shape but don't use UOp.WMMA
  TC_SELECT -- specifies which tensor core(s) to use for optimization (default -1)
    -1: iterates through all available tensor cores in order and uses the first one that matches the requirements (dims and dtypes)
    [0-N]: uses only the n'th tensor core available; useful for search
  TC_OPT -- controls which kinds of kernels may be eligible for tensor cores application (default 2 during BEAM, 1 otherwise)
    0: applies to only kernels with a single reduce axis and direct Ops.LOAD into Ops.MUL
    1: allows kernels with multiple reduce axes and also multiplication of Ops.CAST'd buffers
    2: allows kernels with M, N, K axes that are not multiples of the tensor core dimensions by applying padding those axes as needed
  TC_MIN_GLOBALS -- do not upcast N when it would drop the specified global count
  TC_CTA_SMEM -- CUDA sm_80+: use a 128x128 (or 64x128) CTA tile with a K tile of 32 whose operand tiles are staged in shared memory
  """
  # NOTE: unless TC_OPT is > 0, we only trigger tensor cores if there's only one reduce axis
  if USE_TC > 0 and (len(k.axes_of(reduce=True)) == 1 or (TC_OPT.value >= 1)):
    for axis in range(3):
      tk = k.copy()
      # check TC first and apply hand-coded opts if successful
      try: rngs = tk.apply_opt(Opt(OptOps.TC, axis, (TC_SELECT.value, TC_OPT.value, USE_TC.value)))
      except KernelOptError: continue
      def split(idx, size, atype): rngs[idx] = tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(rngs[idx]), (size, atype)))[0]
      if TC_CTA_SMEM and cta_smem_supported(k.ren) and (ck:=_cta_smem_tiles(tk, rngs)) is not None: return ck
      if TC_MIN_GLOBALS: # attempt to upcast M, local N, upcast N, skipping upcast N if we'd end up with too few globals
        if (size:=next(filter(lambda sz: rngs[1].src[0].divides(sz) is not None, [5,4,3,2]), None)) is not None: split(1, size, AxisType.UPCAST)
        if (size:=next(filter(lambda sz: rngs[0].src[0].divides(sz) is not None, [4,2]), None)) is not None: split(0, size, AxisType.LOCAL)
        if ((size:=next(filter(lambda sz: rngs[0].src[0].divides(sz) is not None, [5,4,3,2]), None)) is not None and
            resolve(prod(tk.full_shape[i] for i in tk.axes_of(AxisType.GLOBAL)) >= size*TC_MIN_GLOBALS.value, False)): split(0, size, AxisType.UPCAST)
      else: # attempt to upcast M, N, local N
        for i in [1,0]:
          if (size:=next(filter(lambda sz: rngs[i].src[0].divides(sz) is not None, [5,4,3,2]), None)) is not None: split(i, size, AxisType.UPCAST)
        if (size:=next(filter(lambda sz: rngs[0].src[0].divides(sz) is not None, [4,2]), None)) is not None: split(0, size, AxisType.LOCAL)
      return tk

  # make a copy so it does not mutate the input
  k = k.copy()

  # upcast float4 images, this must be early so we don't accidentally add locals before the upcast
  if IMAGE:
    for buf_index,buf in enumerate(k.bufs):
      if image_valid_dims(buf.src[0].dtype, buf.src[0].max_numel(), k.ren.target.arch):
        idx = k.bufs[buf_index].src[1]
        # IMAGE upcasts require one validity shared by all four unit-stride lanes so memory_coalescing can combine them into one vector read.
        unit_stride_axes_mul_4 = [k.rngs.index(c) for c in idx.get_idx().split_uop(Ops.ADD) if
          c.op is Ops.RANGE and (c.vmax+1)%4 == 0 and c not in idx.get_valid().backward_slice]
        if unit_stride_axes_mul_4 and (axis:=unit_stride_axes_mul_4[0]) in k.upcastable_dims(reduce=None):
          k.apply_opt(Opt(OptOps.SPLIT, axis, (4, AxisType.UPCAST)))

  # matvec: stream the matrix once at full memory bandwidth, the expression between the loads and the reduce can be anything elementwise
  if W3A and (mv:=matvec(k)) is not None: return mv
  # should use matvec - TODO: adjust/tune based on the wide vs tall/large vs small mat
  MV_BLOCKSIZE, MV_THREADS_PER_ROW, MV_ROWS_PER_THREAD = getenv("MV_BLOCKSIZE", 4), getenv("MV_THREADS_PER_ROW", 8), getenv("MV_ROWS_PER_THREAD", 4)
  if not W3A and k.ren.has_local and getenv("MV",1) != 0 and (MV_BLOCKSIZE > 1 or MV_THREADS_PER_ROW > 1 or MV_ROWS_PER_THREAD > 1) and  \
    k.reduceop is not None and k.reduceop.arg[0] is Ops.ADD and len(k.full_shape) >= 2 and k.ren.has_shared and \
    (mulop:=k.reduceop.src[0]).op is Ops.MUL and mulop.src[0].op is Ops.INDEX and mulop.src[1].op is Ops.INDEX:
    idx0, idx1 = mulop.src[0].src[1].get_idx(), mulop.src[1].src[1].get_idx()
    if reduce_axes:=k.axes_of(AxisType.WEAK, reduce=True):
      first_reduce_rng = k.rngs[reduce_axes[0]]
      if any(u is first_reduce_rng for u in idx0.split_uop(Ops.ADD)) and all(r in idx1.ranges for r in idx0.ranges):
        for global_idx in k.axes_of(AxisType.GLOBAL):
          if first_reduce_rng.src[0].divides(MV_THREADS_PER_ROW) is not None and k.full_shape[global_idx]%(MV_BLOCKSIZE*MV_ROWS_PER_THREAD) == 0:
            if DEBUG >= 3:
              print(f"MATVEC: {k.full_shape=} {first_reduce_rng.render()} {MV_BLOCKSIZE=} {MV_THREADS_PER_ROW=} {MV_ROWS_PER_THREAD=}")
            try:
              if MV_THREADS_PER_ROW > 1: k.apply_opt(Opt(OptOps.SPLIT, reduce_axes[0], (MV_THREADS_PER_ROW, AxisType.LOCAL)))
            except KernelOptError: pass
            if MV_BLOCKSIZE > 1: k.apply_opt(Opt(OptOps.SPLIT, global_idx, (MV_BLOCKSIZE, AxisType.LOCAL)))
            if MV_ROWS_PER_THREAD > 1: k.apply_opt(Opt(OptOps.SPLIT, global_idx, (MV_ROWS_PER_THREAD, AxisType.UPCAST)))
            return k

  # are we grouping? (requires local shape support)
  if resolve(prod(k.full_shape[i] for i in k.upcastable_dims()) <= (240 if k.ren.target.device == "QCOM" else 2048), False):
    for axis in k.axes_of(AxisType.WEAK, reduce=True)[:3]:
      try:
        k.apply_opt(Opt(OptOps.SPLIT, axis, (16, AxisType.LOCAL, True)))
        break
      except KernelOptError: pass

  # no more opt if we are grouping
  if k.group_for_reduces: return k

  # **** below this line need to be optional and benchmarked ****

  # if there are small dims with lots of valid masks, upcast them (they might be from Tensor.stack)
  to_upcast: list[int] = []
  where_gate_rngs = {r for u in k.ast.backward_slice if u.op is Ops.WHERE for r in u.src[0].ranges}
  # upcast leading axes first (hack-ish for winograd; we actually want to upcast masked axes with low stride first)
  for axis in k.upcastable_dims():
    # for Schedule, we check if the range is used in INDEX gates or WHERE gates
    is_masked = k.rngs[axis] in where_gate_rngs
    if k.full_shape[axis] <= 7 and is_masked and prod(k.full_shape[j] for j in to_upcast) * k.full_shape[axis] <= 7 * 7:
      # upcasting a masked global axis moves that range out of the launch grid into each work-item
      # under IMAGE, skip the upcast unless enough global work-items remain after it to hide memory latency
      if IMAGE and k.axis_types[axis] is AxisType.GLOBAL:
        global_upcast = prod(k.full_shape[i] for i in to_upcast if k.axis_types[i] is AxisType.GLOBAL) * k.full_shape[axis]
        global_items_after = prod(k.full_shape[i] for i in k.axes_of(AxisType.GLOBAL)) // global_upcast
        if resolve(global_items_after < getenv("OCCUPANCY_FLOOR", 4096), False): continue
      if DEBUG >= 4: print(f"upcasting masked axis : {axis}")
      to_upcast.append(axis)
  for axis in to_upcast[::-1]: k.apply_opt(Opt(OptOps.SPLIT, axis, (0, AxisType.UPCAST)))

  # potentially do more upcasts of non reduce axes based on a heuristic
  is_dsp = k.ren.target.device == "DSP"
  upcasted_axis: set[int] = set()
  while resolve(prod(k.full_shape[i] for i in k.upcastable_dims()) >= 1024) and (k.upcast_size() < 32):
    xb_choices = []
    # consider all upcastable axes with 3 or 4 upcast (128 on the DSP)
    for axis, upcast_amount in itertools.product(k.upcastable_dims(), ([128] if not len(upcasted_axis) else []) if is_dsp else [3,4]):
      # if we haven't upcasted it, it mods, and buffer has stride 0 on axis while having no stride 0 in the upcasted axis already
      if axis in upcasted_axis or k.full_shape[axis]%upcast_amount != 0: continue
      rng = k.rngs[axis]
      if any(rng not in b.src[1].get_idx().backward_slice and all(k.rngs[a] in b.src[1].get_idx().backward_slice
          for a in k.axes_of(AxisType.UPCAST)) for b in k.bufs):
        num_strides, sum_strides = 0, 0
        for b in k.bufs:
          idx = b.src[1].get_idx()
          if rng in idx.backward_slice: num_strides += 1
          for c in idx.split_uop(Ops.ADD):
            if c is rng: sum_strides += 1
            if c.op is Ops.MUL and c.src[0] is rng and c.src[1].op is Ops.CONST: sum_strides += c.src[1].val
            if c.op is Ops.MUL and c.src[1] is rng and c.src[0].op is Ops.CONST: sum_strides += c.src[0].val
        xb_choices.append((num_strides, sum_strides, axis, upcast_amount))
    if xb_choices:
      xb_choices = sorted(xb_choices)
      if DEBUG >= 4: print(f"more upcast axis : {xb_choices}")
      k.apply_opt(Opt(OptOps.SPLIT, xb_choices[0][2], (xb_choices[0][3], AxisType.UPCAST)))
      upcasted_axis.add(xb_choices[0][2])
    else: break

  # if last reduce dim is small(ish), loop unroll the reduce
  # NOTE: this can fail on multireduce with mismatching dimensions, this is okay
  try:
    if (axes:=k.upcastable_dims(reduce=True)) and (k.upcast_size() <= 4 or not k.axes_of(AxisType.UPCAST, reduce=True)) and k.upcast_size() < 64:
      if (s:=k.full_shape[axes[-1]]) <= 32:
        k.apply_opt(Opt(OptOps.SPLIT, axes[-1], (0, AxisType.UPCAST)))
        # if it's small, upcast a second reduce dimension too
        if (axes:=k.upcastable_dims(reduce=True)) and s <= 3 and k.full_shape[axes[-1]] <= 3:
          k.apply_opt(Opt(OptOps.SPLIT, axes[-1], (0, AxisType.UPCAST)))
      elif k.full_shape[axes[-1]] % 4 == 0:
        k.apply_opt(Opt(OptOps.SPLIT, axes[-1], (4, AxisType.UPCAST)))
  except KernelOptError: pass

  # if nothing at all is upcasted and it's easy to, do an upcast
  if not k.axes_of(AxisType.UPCAST) and (axes:=k.upcastable_dims()) and k.full_shape[axes[-1]] % 4 == 0:
    k.apply_opt(Opt(OptOps.SPLIT, axes[-1], (4, AxisType.UPCAST)))

  # **** local groups ****

  if k.ren.has_local:
    if k.ren.target.device == "QCOM":
      # for openpilot: use 32..128 threads per workgroup, at most 8 on the innermost axis
      # apply innermost global axes first so the leading hardware local dims hold the trailing global axes, like gidx
      workgroup = 1
      opts: list[tuple[int, int]] = []
      for axis in [a for a in k.axes_of(AxisType.GLOBAL, AxisType.WEAK, reduce=False) if k.rngs[a].src[0].op is Ops.CONST][-3:][::-1]:
        if (sz:=max(x for x in range(1, min(int(k.full_shape[axis]), 128 // workgroup if opts else 8) + 1) if int(k.full_shape[axis]) % x == 0)) > 1:
          opts.append((axis, sz))
          workgroup *= sz
      if opts and workgroup < 32:  # fill at least one wave: grow the innermost local as much as possible
        axis, sz = opts[0]
        opts[0] = axis, max(x for x in range(1, min(int(k.full_shape[axis]), 128 * sz // workgroup) + 1) if int(k.full_shape[axis]) % x == 0)
      for axis, sz in opts: k.apply_opt(Opt(OptOps.SPLIT, axis, (sz, AxisType.LOCAL)))
    else:
      # prioritize making expand axes local
      local_axis_ranking = [(any(k.rngs[axis] not in b.src[1].get_idx().backward_slice for b in k.bufs), axis) \
                              for axis in k.axes_of(AxisType.GLOBAL, AxisType.WEAK, reduce=False) if k.rngs[axis].src[0].op is Ops.CONST]
      to_local: list[tuple[UOp, int]] = []
      for _, axis in sorted(local_axis_ranking, key=lambda x: (-x[0], -x[1])):
        local_size = prod(sz for _, sz in to_local)
        local_sz: int|None = next((x for x in ([32] * (axis == 0) + [16,8,4,3,2]) if k.full_shape[axis] % x == 0 and local_size * x <= 128), None)
        if local_sz is not None: to_local.append((k.rngs[axis], local_sz))
      for rng, local_sz in sorted(to_local[:3], key=lambda x: k.rngs.index(x[0])):
        k.apply_opt(Opt(OptOps.SPLIT, k.rngs.index(rng), (local_sz, AxisType.LOCAL)))

  return k

def _mv_batch_ok(rows:int) -> bool:
  return rows <= (MV_REUSE.value if MV_MAX_BATCH.value == -1 else MV_MAX_BATCH.value)

def matvec(k:Scheduler) -> Scheduler|None:
  """ y[n] = sum_k f(W[n,k], x[k]) for any elementwise f (casts, bitcasts, dequantization bit math), so fp32/fp16/bf16/mixed/int8/GGUF weights match.
  Each warp reads one contiguous run of the matrix: every thread loads a vector of MV_VEC_BYTES along the matrix's unit-stride reduce axis, 32 lanes
  along that reduce, MV_CTA_THREADS-thread blocks along the rows, and extra warps along the reduce (an in-block group reduce) when there are too few
  rows to keep MV_MIN_THREADS threads loading. Reduce or output axes that the matrix doesn't use (a Q4_0 nibble, batch rows) are upcast to reuse
  its loads. When every row rereads more vector bytes than matrix bytes (fp32 x against int8 weights) and the matrix loads are already full
  width, a thread takes up to MV_ROWS_PER_THREAD rows so the vector is loaded once for all of them; narrow matrix loads (GGUF blocks) unroll
  the next blocks of the matrix instead, since extra rows there cost more parallelism than they save.
  Returns None if the kernel isn't a matvec. """
  if not (k.ren.has_local and k.ren.has_shared and getenv("MV", 1)) or len(k.reduceops) != 1 or k.reduceop is None: return None
  if k.reduceop.arg[0] is not Ops.ADD or not all(isinstance(s, int) for s in k.full_shape): return None
  red, rngs = k.reduce_ranges, k.rngs
  # the reduced expression must be elementwise over loads
  expr = k.reduceop.src[0].toposort(gate=lambda u: u.op is not Ops.INDEX)
  if any(u.op not in GroupOp.Elementwise|{Ops.CONST, Ops.RANGE} for u in expr): return None
  loads = dedup(s for u in expr for s in u.src if s.op is Ops.INDEX)
  if any(r not in rngs for u in loads for r in u.ranges): return None
  # the matrix is the biggest load that uses both output and reduce ranges
  if not (mats:=[u for u in loads if any(r in red for r in u.ranges) and any(r not in red for r in u.ranges)]): return None
  mat = max(mats, key=lambda u: (prod(r.vmax+1 for r in u.ranges)*u.dtype.itemsize, -loads.index(u)))
  terms = list((idx:=mat.src[1].get_idx()).split_uop(Ops.ADD))
  # Only the split Q8 layout has one signed byte per value and one half scale per 32 values.
  q8 = GGUF_Q8_SCHEDULE and len(mats) == 2 and mat.dtype == dtypes.int8 and any(
    u.dtype == dtypes.half and u.src[0].nbytes()*16 == mat.src[0].nbytes() for u in mats)
  term = next((t for t in terms if t.op is Ops.RANGE and t in red), None)
  if term is None and q8:
    term = next((t for t in terms if t.op is Ops.MOD and t.src[0] in red and t.src[1].op is Ops.CONST and t.src[1].arg == 32), None)
  if term is None: return None
  ku = term if term.op is Ops.RANGE else term.src[0]
  divisor = int(ku.vmax+1) if term is ku else int(term.src[1].arg)
  if divisor <= 0 or (ku.vmax+1)%divisor: return None
  red_sz, out_sz = prod(r.vmax+1 for r in red), prod(r.vmax+1 for r in mat.ranges if r not in red)
  # bytes one matrix row reads from the matrix (every load indexed by its rows) and from the vector (every other load)
  rows_of = [r for r in mat.ranges if r not in red]
  def row_bytes(u:UOp) -> int: return prod(r.vmax+1 for r in u.ranges if r not in rows_of)*u.dtype.itemsize
  vec_row = sum(row_bytes(u) for u in loads if not any(r in rows_of for r in u.ranges))
  mat_row = sum(row_bytes(u) for u in loads if any(r in rows_of for r in u.ranges))
  if red_sz < getenv("MV_MIN_REDUCE", 256) or out_sz*red_sz < getenv("MV_MIN_ELEMS", 1<<16): return None
  # a matvec has (almost) no output axes the matrix doesn't index: with M rows of activations (prefill, M > MV_MAX_BATCH) this is a
  # GEMM whose matrix reuse belongs to tensor cores / the tiled upcast+local path below, and matvec would restream the matrix M times
  if not _mv_batch_ok(prod(r.vmax+1 for r in rngs if r not in red and r not in mat.ranges)): return None

  # vector width: the widest vector the renderer loads that divides the axis and keeps every load aligned
  vec_bytes, lanes, cta = getenv("MV_VEC_BYTES", 16), getenv("MV_THREADS_PER_ROW", 32), getenv("MV_CTA_THREADS", 128)
  if min(vec_bytes, lanes, cta) <= 0: return None
  widths = [v for v in k.ren.vector_widths(mat.dtype) if v*mat.dtype.itemsize <= vec_bytes]
  vec = next((v for v in widths if v > 0 and divisor%v == 0 and all(t is term or t.divides(v) is not None for t in terms)), 1)
  # the matrix's other reduce axes by stride (the next contiguous run first), then any other reduce axis
  def stride(r:UOp) -> int: return next((int(t.src[1].arg) for t in terms if t.op is Ops.MUL and t.src[0] is r and t.src[1].op is Ops.CONST), 1<<62)
  mat_red = sorted([r for r in red if r is not ku and r in idx.ranges], key=lambda r: (stride(r), r.arg))
  out_axes = sorted([r for r in mat.ranges if r not in red], key=lambda r: (stride(r), r.arg))
  if DEBUG >= 3: print(f"MATVEC: {k.full_shape=} {mat.dtype=} {vec=} ku={ku.render()} {red_sz=} {out_sz=} {vec_row=} {mat_row=}")

  k = k.copy()
  def split(rng:UOp, amt:int, typ:AxisType) -> UOp:
    # returns the remaining part of rng, the new range is the inner one
    return k.apply_opt(Opt(OptOps.SPLIT, k.rngs.index(rng), (amt, typ)))[0]
  def pow2_div(sz:int, cap:int) -> int: return next(d for d in (1<<i for i in range(cap.bit_length()-1, -1, -1)) if sz%d == 0)
  try:
    if vec > 1: ku = split(ku, vec, AxisType.UPCAST)
    # reuse the matrix loads across the axes it doesn't index
    reuse = 1
    for r in [r for r in rngs if r not in mat.ranges]:
      if (reuse:=reuse*(r.vmax+1)) > MV_REUSE.value: break
      k.apply_opt(Opt(OptOps.SPLIT, k.rngs.index(r), (0, AxisType.UPCAST)))
    def locals_along_reduce(chain:list[UOp], n:int) -> int:
      for i,r in enumerate(chain):
        if n > 1 and (d:=pow2_div(int(r.vmax+1), n)) > 1: chain[i], n = split(r, d, AxisType.LOCAL), n//d
      return n
    # lanes along the reduce, contiguous vectors first, then the next blocks of the matrix
    chain = [ku]+mat_red
    thr = lanes//locals_along_reduce(chain, lanes)
    # rows per thread, only for full width matrix loads: enough that the vector bytes loaded per row don't exceed its matrix bytes
    full = vec*mat.dtype.itemsize >= getenv("MV_LOAD_BYTES", 16)
    cap = 1 if q8 else getenv("MV_ROWS_PER_THREAD", 4)
    if cap <= 0: return None
    rows = pow2_div(out_axes[0].vmax+1, min(cap, max(1, -(-vec_row//max(1, mat_row))))) if full else 1
    # narrow vectors (GGUF blocks are only 2 byte aligned) keep too few bytes in flight per thread: unroll the next blocks of the matrix
    for i,r in enumerate(chain):
      if (n:=getenv("MV_LOAD_BYTES", 16)//(vec*mat.dtype.itemsize*rows)) > 1 and (d:=pow2_div(int(r.vmax+1), n)) > 1:
        chain[i] = split(r, d, AxisType.UPCAST)
        break
    n_ax = out_axes[0]
    if rows > 1: n_ax = split(n_ax, rows, AxisType.UPCAST)
    # warps along the reduce until enough threads are loading: 1024 rows of a long reduce would otherwise leave most SMs idle
    kwarps = 1
    while (out_sz//rows)*thr*kwarps < getenv("MV_MIN_THREADS", 1<<17) and thr*kwarps*2 <= cta: kwarps *= 2
    thr *= kwarps//locals_along_reduce(chain, kwarps)
    # warps along the rows fill the block
    if (d:=pow2_div(n_ax.vmax+1, max(1, cta//thr))) > 1: split(n_ax, d, AxisType.LOCAL)
  except KernelOptError: return None
  return k
