import itertools
from tinygrad.codegen.opt import Opt, OptOps, KernelOptError
from tinygrad.codegen.late.cta_smem import cta_smem_supported
from tinygrad.helpers import getenv, DEBUG, prod, TC_OPT, TC_SELECT, TC_MIN_GLOBALS, USE_TC, IMAGE, TC_CTA_SMEM, TC_CTA_GUARD, round_up
from tinygrad.uop.ops import Ops, UOp, resolve, AxisType
from tinygrad.codegen.late.coalesce import image_valid_dims
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.codegen.opt.cost_model import gpu_model, flat_block_candidates

def _try_cta_tile(k:Scheduler, tc_rngs:list[UOp], um:int, un:int, lm:int, ln:int) -> Scheduler|None:
  # after TC (N=8, M=16, K=16): BM = 16*um*lm, BN = 8*un*ln, threads = 32*lm*ln
  tk, rngs = k.copy(), list(tc_rngs)
  try:
    for idx, size, atype in ((1, um, AxisType.UPCAST), (0, un, AxisType.UPCAST), (1, lm, AxisType.LOCAL), (0, ln, AxisType.LOCAL)):
      if size == 1: continue
      if rngs[idx].src[0].divides(size) is None: raise KernelOptError(f"{size} does not divide axis")
      rngs[idx] = tk.apply_opt(Opt(OptOps.SPLIT, tk.rngs.index(rngs[idx]), (size, atype)))[0]
  except KernelOptError: return None
  return tk

def _cta_smem_tiles(k:Scheduler, tc_rngs:list[UOp]) -> Scheduler|None:
  if TC_CTA_SMEM.value < 3:
    # O15 exact tile picker (byte-identical)
    best = None
    for ln in (4, 2, 1):
      if (tk:=_try_cta_tile(k, tc_rngs, 4, 4, 2, ln)) is None: continue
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
  n_sm = 58 if getattr(k.ren.target, "arch", "") == "sm_89" else 108
  # 128x128_4w runs 2 CTAs/SM (8 warps/SM, 64x64 warp tile); require >=3*n_sm (1.5 full 2-CTA waves) so small-M/2048^3
  # drop to 64x128_4w (eliminating tail-wave under-occupancy while 64x128 auto-selects KG=4/BK64 full-cache-line rows).
  # (upcast m, upcast n, local m, local n, min grid): 128x128 (4 warps of 64x64, 2 CTAs/SM), 64x128 (4w of 32x64, >=2 CTAs/SM),
  # 128x64 (4w of 64x32), 64x64 (4w of 32x32), 128x32 (2w)
  cands = [(4, 8, 2, 2, 3 * n_sm), (2, 8, 2, 2, n_sm), (4, 4, 2, 2, n_sm), (2, 4, 2, 2, 1), (4, 4, 2, 1, 1)]
  # a fused gate*up keeps two accumulator sets: cap the warp tile at 64 accumulators per thread (no 64x64 warp tile, no spills)
  paired = len(k.reduceops) == 2
  # TC_CTA_GUARD >= 7: a fused gate*up takes 128x64 tiles once its grid has >= 16 CTAs per SM, else 64x64 (O23F: 5-8% faster
  # end to end on the 32-layer Llama-3-8B prefill on A100 than the 64x128 tile picked above)
  if paired and TC_CTA_GUARD.value >= 7: cands = [(4, 4, 2, 2, 16 * n_sm), (2, 4, 2, 2, 1), (4, 4, 2, 1, 1)]
  best = None
  for um, un, lm, ln, min_g in cands:
    if paired and 4 * um * un > 64: continue
    if (tk:=_try_cta_tile(k, tc_rngs, um, un, lm, ln)) is None: continue
    best = tk
    if not resolve((grid:=prod(tk.full_shape[i] for i in tk.axes_of(AxisType.GLOBAL))) >= min_g, False): continue
    # TC_CTA_GUARD >= 8: a single GEMM whose 128x128 grid leaves its last 2-CTA/SM wave under 85% full takes 128x64 tiles instead (O23I:
    # the Llama-3-8B o and down projections at S=2048 fill 512/648 and run ~4-5% faster; qkv fills 768/864 and keeps 128x128)
    if TC_CTA_GUARD.value >= 8 and not paired and (um, un) == (4, 8) and isinstance(grid, int) and grid < 0.85 * round_up(grid, 2 * n_sm):
      best = _try_cta_tile(k, tc_rngs, 4, 4, 2, 2) or tk
    break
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
  TC_CTA_SMEM -- CUDA sm_80+: use a 64x64 to 128x128 CTA tile whose operand tiles are staged in shared memory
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

  # should use matvec - TODO: adjust/tune based on the wide vs tall/large vs small mat
  MV_BLOCKSIZE, MV_THREADS_PER_ROW, MV_ROWS_PER_THREAD = getenv("MV_BLOCKSIZE", 4), getenv("MV_THREADS_PER_ROW", 8), getenv("MV_ROWS_PER_THREAD", 4)
  if k.ren.has_local and getenv("MV",1) != 0 and (MV_BLOCKSIZE > 1 or MV_THREADS_PER_ROW > 1 or MV_ROWS_PER_THREAD > 1) and  \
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
        if TC_CTA_GUARD.value >= 12 and k.ren.has_local and k.ren.has_shared and isinstance(k.full_shape[axis], int) and k.full_shape[axis] >= 256:
          if k.full_shape[axis] % 4 == 0: k.apply_opt(Opt(OptOps.SPLIT, axis, (4, AxisType.UPCAST)))
          if (gsz:=next((x for x in (128, 64, 32, 16) if k.full_shape[axis] % x == 0), 0)):
            k.apply_opt(Opt(OptOps.SPLIT, axis, (gsz, AxisType.LOCAL, False)))
            break
        k.apply_opt(Opt(OptOps.SPLIT, axis, (16, AxisType.LOCAL, True)))
        break
      except KernelOptError: pass

  if TC_CTA_GUARD.value >= 12 and not k.group_for_reduces and k.ren.has_local and k.ren.has_shared and len(uax:=k.upcastable_dims()) == 1:
    if isinstance(k.full_shape[uax[0]], int) and 2048 < k.full_shape[uax[0]] <= 4096 and k.full_shape[uax[0]] % 64 == 0:
      for axis in k.axes_of(AxisType.WEAK, reduce=True)[:1]:
        if isinstance(k.full_shape[axis], int) and k.full_shape[axis] >= 512 and k.full_shape[axis] % 8 == 0:
          try:
            rrng = k.rngs[axis]
            k.apply_opt(Opt(OptOps.SPLIT, uax[0], (4, AxisType.UPCAST)))
            k.apply_opt(Opt(OptOps.SPLIT, uax[0], (16, AxisType.LOCAL)))
            k.apply_opt(Opt(OptOps.SPLIT, k.rngs.index(rrng), (8, AxisType.LOCAL, False)))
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
      # a reduce-free kernel with one local axis (a flat elementwise kernel: the optimizer step, casts) takes the block size the occupancy
      # model ranks first (128 on A100/L4), not 32: 32-thread blocks cap an A100 SM at 32 blocks = 1024 of its 2048 threads
      wide = flat_block_candidates(gpu_model(getattr(k.ren.target, "arch", None))) if len(local_axis_ranking) == 1 and not k.reduceops else []
      for _, axis in sorted(local_axis_ranking, key=lambda x: (-x[0], -x[1])):
        local_size = prod(sz for _, sz in to_local)
        local_sz: int|None = next((x for x in wide+[32]*(axis == 0)+[16,8,4,3,2] if k.full_shape[axis] % x == 0 and local_size * x <= 128), None)
        if local_sz is not None: to_local.append((k.rngs[axis], local_sz))
      for rng, local_sz in sorted(to_local[:3], key=lambda x: k.rngs.index(x[0])):
        k.apply_opt(Opt(OptOps.SPLIT, k.rngs.index(rng), (local_sz, AxisType.LOCAL)))

  return k
