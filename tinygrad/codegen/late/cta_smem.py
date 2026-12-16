# O16 / O17: cooperative CTA shared-memory tile staging for tensor-core reduce loops (sm_80+ CUDA). Opt-in: TC_CTA_SMEM.
#   TC_CTA_SMEM=1|2  O16B: 2-stage cp.async double buffer with +16B padded SMEM (1 __syncthreads per K step), split or disjoint
#                  K-loop nests, small (fused norm) operands left in global memory.
#   TC_CTA_SMEM=3  O17 microarch: bank-conflict-free XOR-swizzled SMEM (0 pad waste), multi-stage cp.async.cg pipeline,
#                  optional K-slice grouping (BK=32/64 via uniform guard, 2x-4x fewer barriers & wider row coalescing),
#                  thread-verified ldmatrix.sync.aligned.m8n8.x4/.x2 (paired B x4, .trans, staggered A prefetch), and
#                  2D Group-M L2 CTA grid swizzling.
from __future__ import annotations
from typing import Any, Callable, TYPE_CHECKING
if TYPE_CHECKING: import numpy as np  # numpy is optional for tinygrad: imported lazily, only when the pass runs
from tinygrad.uop.ops import UOp, Ops, ParamArg, graph_rewrite, PatternMatcher, UPat
from tinygrad.uop.symbolic import symbolic
from tinygrad.uop.weak import pm_cast_const
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.helpers import TC_CTA_SMEM, TC_CTA_STAGES, TC_CTA_KGROUP, DEBUG, prod

PAD_BYTES = 16   # row padding when XOR swizzle is off: keeps 16-byte alignment and spreads fragment rows over all 32 banks
VEC_BYTES = 16   # cooperative copy width per thread (one LDG.128 / one cp.async.cg)

def cta_smem_supported(ren) -> bool:
  arch = getattr(getattr(ren, "target", None), "arch", "") or ""
  if type(ren).__name__ != "CUDARenderer" or not arch.startswith("sm_"): return False
  try: return int(arch[3:].rstrip("a").rstrip("f")) >= 80
  except ValueError: return False

def _cval(u:UOp) -> int|None:
  while u.op is Ops.CAST: u = u.src[0]
  return int(u.arg) if u.op is Ops.CONST and isinstance(u.arg, int) else None

class _Skip(Exception): pass

def _cint(u:UOp, why:str) -> int:
  if (v:=_cval(u)) is None: raise _Skip(why)
  return v

def _tdiv(a, b): return np.where((a < 0) != (b < 0), -(np.abs(a) // np.abs(b)), np.abs(a) // np.abs(b))
_EVAL: dict[Ops, Callable[..., Any]] = {Ops.ADD: lambda a,b: a+b, Ops.SUB: lambda a,b: a-b, Ops.MUL: lambda a,b: a*b, Ops.MULACC: lambda a,b,c: a*b+c,
         Ops.DIV: lambda a,b: a // b, Ops.MOD: lambda a,b: a % b, Ops.TRUNCDIV: _tdiv, Ops.TRUNCMOD: lambda a,b: a - b*_tdiv(a, b),
         Ops.SHL: lambda a,b: a << b, Ops.SHR: lambda a,b: a >> b, Ops.AND: lambda a,b: a & b, Ops.OR: lambda a,b: a | b,
         Ops.XOR: lambda a,b: a ^ b, Ops.MAX: lambda a,b: np.maximum(a, b), Ops.CMPLT: lambda a,b: a < b, Ops.CMPNE: lambda a,b: a != b,
         Ops.CMPEQ: lambda a,b: a == b, Ops.NEG: lambda a: -a, Ops.WHERE: lambda *a: np.where(*a)}

def _eval(u:UOp, env:dict[UOp, np.ndarray], memo:dict[UOp, np.ndarray]) -> np.ndarray:
  if (m:=memo.get(u)) is not None: return m
  r: Any
  if u in env: r = env[u]
  elif u.op is Ops.CONST:
    if not isinstance(u.arg, (int, bool)): raise _Skip(f"const {u.arg!r}")
    r = np.int64(u.arg)
  elif u.op is Ops.CAST:
    if not (dtypes.is_int(u.dtype) or u.dtype == dtypes.bool): raise _Skip(f"cast to {u.dtype}")
    r = _eval(u.src[0], env, memo)
  elif (fxn:=_EVAL.get(u.op)) is not None: r = fxn(*[_eval(s, env, memo) for s in u.src])
  else: raise _Skip(f"cannot evaluate {u.op}")
  memo[u] = r = np.asarray(r, dtype=np.int64) if not isinstance(r, np.ndarray) or r.dtype != bool else r
  return r

def _box(f:np.ndarray) -> tuple[int, int, int, int]|None:
  # f: sorted unique element offsets -> (base, H, W, R) if f == base + row*R + col for row < H, col < W
  base, n = int(f[0]), len(f)
  d = np.diff(f)
  W = int(np.argmax(d != 1)) + 1 if (d != 1).any() else n
  if n % W: return None
  H = n // W
  R = int(f[W] - base) if H > 1 else W
  if R < W: return None
  want = base + (np.arange(H, dtype=np.int64)[:, None] * R + np.arange(W, dtype=np.int64)[None, :]).ravel()
  return (base, H, W, R) if np.array_equal(f, want) else None

# DIV/MOD were already lowered in this kernel; the new index math only divides non-negative values by positive constants
def _lower_divmod(d:UOp, x:UOp, c:UOp) -> UOp|None:
  if (v:=_cval(c)) is None or v <= 0: return None
  if v & (v - 1): return x.alu(Ops.TRUNCDIV if d.op is Ops.DIV else Ops.TRUNCMOD, c)
  return x >> _sconst(v.bit_length() - 1) if d.op is Ops.DIV else x & _sconst(v - 1)
pm_lower_divmod = PatternMatcher([(UPat((Ops.DIV, Ops.MOD), src=(UPat.var("x"), UPat.var("c")), name="d"), _lower_divmod)])

def _sconst(v:int) -> UOp: return UOp.const(v, dtypes.int32)
def _simp(u:UOp) -> UOp: return graph_rewrite(u, symbolic, name="cta_smem index")

_ISSUE = (f'asm volatile("cp.async.cg.shared.global [%0], [%1], {VEC_BYTES};\\n" :: '
          '"r"((unsigned)__cvta_generic_to_shared({0})), "l"({1}) : "memory");')
_COMMIT = 'asm volatile("cp.async.commit_group;\\n" ::: "memory");'
_WAIT = 'asm volatile("cp.async.wait_group {n};\\n" ::: "memory");'

LAST: dict = {}  # last decision, for harnesses/reports: {"engaged": bool, "reason": str, "tiles": [...]}

def _swiz_params(H:int, W:int, vec:int, use_swizzle:bool) -> tuple[int, int, int, int]|None:
  # XOR swizzle over 16B chunks (vec elements): (s_bits, r_shift, mask, row_stride) or None (use +PAD_BYTES)
  wv = W // vec
  if not (use_swizzle and H > 1 and vec == 8 and wv >= 2 and (wv & (wv - 1)) == 0): return None
  s_bits = min(3, wv.bit_length() - 1)
  return (s_bits, 3 - s_bits, (1 << s_bits) - 1, W)

def _swz(row:UOp, cv:UOp, swiz:tuple[int, int, int, int]) -> UOp:
  # 16B chunk cv of row, XOR-swizzled: row*stride + ((cv ^ ((row >> r_shift) & mask)) << 3)
  rm = (row >> _sconst(swiz[1])) if swiz[1] else row
  return row * _sconst(swiz[3]) + ((cv ^ (rm & _sconst(swiz[2]))) << _sconst(3))

def _smem_chunk_off(row:UOp, cv:UOp, W:int, pad:int, vec:int, swiz:tuple[int, int, int, int]|None) -> UOp:
  return _simp(row * _sconst(W + pad) + cv * _sconst(vec) if swiz is None else _swz(row, cv, swiz))

def _smem_elem_off(row:UOp, col:UOp, H:int, W:int, pad:int, swiz:tuple[int, int, int, int]|None) -> UOp:
  if H <= 1 or swiz is None: return _simp(col if H <= 1 else row * _sconst(W + pad) + col)
  return _simp(_swz(row, col >> _sconst(3), swiz) + (col & _sconst(7)))

def _can_hoist_ksub(W:int, vec:int, swiz:tuple[int, int, int, int]|None, k_axis:str|None, step:int) -> bool:
  sv = step // vec
  if k_axis == "col": return swiz is None or (step % vec == 0 and sv >= 1 and (sv & (sv - 1)) == 0 and (W & (W - 1)) == 0)
  return k_axis == "row" and (swiz is None or step % 8 == 0)

def _stack_elem_idx(e:UOp) -> tuple[UOp, UOp]|None:
  # Extract (PARAM, flat_idx) for a scalar element inside an Ops.STACK feeding WMMA
  if e.op is Ops.LOAD and len(e.src) == 1 and e.src[0].op is Ops.INDEX and len(e.src[0].src) == 2:
    return (e.src[0].src[0], e.src[0].src[1])
  if e.op is Ops.INDEX and len(e.src) == 2 and e.src[0].op is Ops.LOAD and len(e.src[0].src) == 1 and e.src[0].src[0].op is Ops.SHRINK:
    sh = e.src[0].src[0]
    if (off:=_cval(e.src[1])) is not None: return (sh.src[0], sh.src[1] + _sconst(off) if off else sh.src[1])
  return None

def _fit_warp_linear(vals:np.ndarray, warp_sps:list[UOp], warp_szs:list[int]) -> UOp|None:
  # Fit vals[0..n_warps-1] == base + sum(coef_j * warp_sp_j) and verify exact match over every warp
  base = int(vals[0])
  u, stride = _sconst(base), 1
  recon = np.full(len(vals), base, dtype=np.int64)
  widx = np.arange(len(vals), dtype=np.int64)
  for sp, sz in zip(warp_sps, warp_szs):
    if sz > 1:
      c = int(vals[stride]) - base
      if c:
        u = u + (sp if c == 1 else sp * _sconst(c))
        recon = recon + c * ((widx // stride) % sz)
    stride *= sz
  return _simp(u) if np.array_equal(recon, vals) else None

def _match_ldm_fragments(wmmas:list[UOp], plan_map:dict[UOp, tuple], lenv:dict[UOp, np.ndarray],
                         zero_env:dict[UOp, np.ndarray], lsp:list[UOp], lsz:list[int]) -> dict[UOp, dict]:
  # Match unique Ops.STACK inputs of m16n8k16 WMMAs to verified ldmatrix.m8n8.x4/.x2 descriptors (with paired B -> x4)
  if not lsz or lsz[0] != 32: return {}
  n_warps = prod(lsz[1:])
  warp_sps, warp_szs = lsp[1:], lsz[1:]
  lane = np.arange(32, dtype=np.int64)
  grp, tid4 = lane >> 2, lane & 3
  exp_a_m = np.stack([grp, grp, grp + 8, grp + 8, grp, grp, grp + 8, grp + 8])
  exp_a_k = np.stack([2*tid4, 2*tid4+1, 2*tid4, 2*tid4+1, 2*tid4+8, 2*tid4+9, 2*tid4+8, 2*tid4+9])
  exp_b_n = np.stack([grp, grp, grp, grp])
  exp_b_k = np.stack([2*tid4, 2*tid4+1, 2*tid4+8, 2*tid4+9])

  env = {**lenv, **zero_env}
  memo: dict[UOp, np.ndarray] = {}
  matched: dict[UOp, dict] = {}
  for frag in dict.fromkeys(s for w in wmmas if w.arg[0] == (8, 16, 16) and w.arg[1] in (dtypes.half, dtypes.bfloat16) for s in w.src[:2]):
    if frag.op is not Ops.STACK or frag.dtype not in (dtypes.half, dtypes.bfloat16) or len(frag.src) not in (4, 8): continue
    elems = [_stack_elem_idx(e) for e in frag.src]
    if any(x is None for x in elems): continue
    p = elems[0][0]  # type: ignore[index]
    if p not in plan_map or any(x[0] is not p for x in elems): continue  # type: ignore[index]
    b0, H0, W0, R = plan_map[p]
    if p.dtype != frag.dtype or p.dtype.itemsize != 2 or H0 <= 1 or W0 < 16: continue
    E = len(frag.src)
    arrs = [(np.broadcast_to(_eval(x[1], env, memo), (n_warps * 32,)) - b0).reshape(n_warps, 32) for x in elems]  # type: ignore[index]
    rows_a, cols_a = np.stack([a // R for a in arrs]), np.stack([a % R for a in arrs])
    exp_mn, exp_k = (exp_a_m, exp_a_k) if E == 8 else (exp_b_n, exp_b_k)
    mn_sz = 16 if E == 8 else 8
    for trans in (False, True):
      rd = rows_a - (exp_k[:, None, :] if trans else exp_mn[:, None, :])
      cd = cols_a - (exp_mn[:, None, :] if trans else exp_k[:, None, :])
      r0, c0 = rd[0, :, 0], cd[0, :, 0]
      if not (np.all(rd == r0[None, :, None]) and np.all(cd == c0[None, :, None])): continue
      h_need, w_need = (16, mn_sz) if trans else (mn_sz, 16)
      if np.any(r0 < 0) or np.any(r0 + h_need > H0) or np.any(c0 < 0) or np.any(c0 + w_need > W0) or np.any(c0 % 8 != 0): continue
      r0_u, c0_u = _fit_warp_linear(r0, warp_sps, warp_szs), _fit_warp_linear(c0, warp_sps, warp_szs)
      if r0_u is None or c0_u is None: continue
      matched[frag] = dict(frag=frag, p=p, E=E, trans=trans, r0=r0, c0=c0, r0_u=r0_u, c0_u=c0_u, kind="a" if E == 8 else "b")
      break
  return matched

def _try_kgroup(base_plans:list[tuple], K:int, T:int, budget:int, req_kg:int, req_stages:int, use_swizzle:bool) -> tuple[int, int, list[tuple]]:
  # Try grouping KG in {req_kg, ..., 1} consecutive K-steps into one BK=16*KG SMEM tile (0 extra regs, wider coalescing, fewer barriers)
  for kg in [kg for kg in (4, 2, 1) if kg <= req_kg and (kg == 1 or (K >= 2 * kg and K % kg == 0))]:
    expanded = []
    for p, lds, b0, H0, W0, R, coef, vec in base_plans:
      ck = coef[-1]
      if kg == 1: H, W, k_axis, step = H0, W0, None, 0
      elif ck == W0 and W0 * kg <= R and (H0 * W0 * kg // vec) % T == 0: H, W, k_axis, step = H0, W0 * kg, "col", W0
      elif ck == H0 * R and (H0 * kg * W0 // vec) % T == 0: H, W, k_axis, step = H0 * kg, W0, "row", H0
      else: break
      swiz = _swiz_params(H, W, vec, use_swizzle)
      pad = 0 if swiz is not None else (PAD_BYTES // p.dtype.itemsize)
      expanded.append((p, lds, b0, H0, W0, H, W, R, coef[:-1] + [ck * kg], vec, pad, swiz, H * (W + pad), k_axis, step))
    else:
      one_bytes = sum(x[12] * x[0].dtype.itemsize for x in expanded)
      cand_s = [min(req_stages, K // kg)] if req_stages >= 2 else [s for s in (4, 2) if s <= K // kg]
      if (S:=next((s for s in cand_s if one_bytes * s <= budget), None)) is not None: return kg, S, expanded
  raise _Skip(f"shared memory over budget {budget} B")

def apply_cta_smem(sink:UOp, ren) -> UOp:
  if not TC_CTA_SMEM or not cta_smem_supported(ren): return sink
  global np
  try:
    try: import numpy as np
    except ImportError as e: raise _Skip("numpy is not installed") from e
    return _apply(sink, ren, TC_CTA_SMEM.value >= 3)
  except _Skip as e:
    LAST.clear()
    LAST.update(engaged=False, reason=str(e))
    if DEBUG >= 3: print(f"cta_smem: skipped: {e}")
    return sink

def _kloops(w:UOp) -> tuple[UOp, ...]: return tuple(sorted([x for x in w.ranges if x.op is Ops.RANGE], key=lambda x: x.arg))
def _vt(dt, n:int) -> str: return f"{'half' if dt == dtypes.half else 'nv_bfloat16'}{n}"

def _footprint(lds:list[tuple[UOp, int]], env:dict[UOp, np.ndarray]) -> np.ndarray:
  memo: dict = {}
  return np.unique(np.concatenate([(_eval(ld.src[0].src[1], env, memo)[..., None] + np.arange(n, dtype=np.int64)).ravel() for ld, n in lds]))

def _sample_pts(vmax:list[int]) -> list[tuple[int, ...]]:
  # sample points for the translation check: origin, each variable at 1 and at max, all at max, and a few seeded random points
  n = len(vmax)
  pts = [tuple(0 for _ in vmax)]
  for i, m in enumerate(vmax):
    if m >= 1: pts += [tuple(1 if j == i else 0 for j in range(n)), tuple(m if j == i else 0 for j in range(n))]
  rng = np.random.default_rng(13)
  return pts + [tuple(vmax)] + [tuple(int(rng.integers(0, m + 1)) for m in vmax) for _ in range(6)]

def _plan(p:UOp, lds, lenv, var:list[UOp], vmax:list[int], pts, T:int) -> tuple[int, int, int, int, list[int], int]:
  # the per-step footprint must be a dense, 16-byte aligned 2D box that translates linearly in the block ids and K loops
  vec = VEC_BYTES // p.dtype.itemsize
  def fp(pt): return _footprint(lds, {**lenv, **{v: np.asarray(x, dtype=np.int64) for v, x in zip(var, pt)}})
  if (bx:=_box(f0:=fp(pts[0]))) is None: raise _Skip(f"{p.arg.slot}: footprint is not a dense 2D box")
  b0, H, W, R = bx
  coef = [0 if m < 1 else int(fp(tuple(1 if j == i else 0 for j in range(len(var))))[0]) - b0 for i, m in enumerate(vmax)]
  for pt in pts[1:]:
    if not np.array_equal(fp(pt), f0 + sum(c * x for c, x in zip(coef, pt))):
      raise _Skip(f"{p.arg.slot}: footprint is not a translation in the block ids / k")
  if W % vec or R % vec or b0 % vec or any(c % vec for c in coef): raise _Skip(f"{p.arg.slot}: tile not {VEC_BYTES}-byte aligned")
  if (H * W // vec) % T: raise _Skip(f"{p.arg.slot}: {H * W // vec} 16-byte chunks do not split over {T} threads")
  return b0, H, W, R, coef, vec

# O16B (mode 2) stages disjoint and split K nests and leaves small norm operands global; O17 (mode 3) needs one K loop, two operands
SMALL_BYTES = 512
def _apply(sink:UOp, ren, o17:bool) -> UOp:
  topo = list(sink.toposort())
  wmmas = [u for u in topo if u.op is Ops.WMMA]
  rngs = [u for u in topo if u.op is Ops.RANGE]
  # K-loop nests: the loops each WMMA runs in, outermost first (a split K axis orders by its RANGE arg)
  nests = list(dict.fromkeys(_kloops(w) for w in wmmas))
  flat = [x for nest in nests for x in nest]
  if not wmmas or not all(nests) or len(flat) != len(set(flat)) or set(flat) != set(rngs): raise _Skip("loops are not disjoint WMMA K-loop nests")
  if o17 and len(flat) != 1: raise _Skip("not a single-reduce-loop WMMA kernel")
  if any(len(nest) > 2 for nest in nests): raise _Skip("K-loop nest deeper than 2")
  if any(x.src[0].op is Ops.AFTER for x in rngs): raise _Skip("loop already pipelined")
  specials = [u for u in topo if u.op is Ops.SPECIAL]
  lsp = sorted([u for u in specials if str(u.arg).startswith("l")], key=lambda u: str(u.arg))
  gsp = sorted([u for u in specials if str(u.arg).startswith("g")], key=lambda u: str(u.arg))
  if len(lsp) + len(gsp) != len(specials): raise _Skip("unknown special")
  lsz, gsz = [_cint(s.src[0], "symbolic launch dims") for s in lsp], [_cint(s.src[0], "symbolic launch dims") for s in gsp]
  T = prod(lsz)
  # every thread id combination, flattened (lsp[0] fastest, matching tid below)
  grids = np.meshgrid(*[np.arange(n, dtype=np.int64) for n in lsz[::-1]], indexing="ij")[::-1] if lsz else []
  lenv = {s: g.ravel() for s, g in zip(lsp, grids)}
  tid, stride = _sconst(0), 1
  for s, n in zip(lsp, lsz): tid, stride = tid + (s if stride == 1 else s * _sconst(stride)), stride * n

  used = sum(u.dtype.itemsize * int(_cval(u.src[0]) or 0) for u in topo if u.op is Ops.BUFFER and u.addrspace is AddrSpace.LOCAL)
  budget, slot = ren.shared_max - used, max([u.arg.slot for u in topo if u.op is Ops.BUFFER], default=0) + 1
  repl: dict[UOp, UOp] = {}
  rsub: dict[UOp, UOp] = {}
  unstaged: list[int] = []
  plans_all: list[tuple] = []
  n_x4 = n_x2 = 0
  def vshrink(base:UOp, off:UOp, n:int) -> UOp: return UOp(Ops.SHRINK, src=(base, off, UOp.const(n, dtypes.weakint).cast(dtypes.int32)))
  for ks in nests:
    nest_w = [w for w in wmmas if _kloops(w) == ks]
    r = ks[-1]  # the innermost loop steps the K tile
    Ks = [_cint(x.src[0], "symbolic K loop") for x in ks]
    if prod(Ks) < 2: raise _Skip("trivial K loop")
    feeding = {x for w in nest_w for x in w.backward_slice}
    # global loads inside the loop that feed the WMMAs, grouped by buffer
    groups: dict[UOp, list[tuple[UOp, int]]] = {}
    for u in topo:
      if u.op is not Ops.LOAD or u not in feeding or r not in u.ranges: continue
      ix = u.src[0]
      if ix.op not in (Ops.INDEX, Ops.SHRINK) or ix.src[0].op is not Ops.PARAM or ix.src[0].addrspace is not AddrSpace.GLOBAL: continue
      if len(u.src) != 1 or (ix.op is Ops.INDEX and len(ix.src) != 2): raise _Skip("gated (padded) tensor core load")
      groups.setdefault(ix.src[0], []).append((u, 1 if ix.op is Ops.INDEX else _cint(ix.src[2], "symbolic vector width")))
    if not groups: raise _Skip("no global loads in the reduce loop")

    var = gsp + list(ks)
    vmax = [n - 1 for n in gsz] + [n - 1 for n in Ks]
    pts = _sample_pts(vmax)
    zero_env = {v: np.asarray(0, dtype=np.int64) for v in var}
    base = []
    for p, lds in groups.items():
      # a fused norm vector is too small to partition across all threads: it stays global
      small = len(_footprint(lds, {**lenv, **zero_env})) * p.dtype.itemsize <= SMALL_BYTES
      if o17 and small: continue
      try:
        b0, H, W, R, coef, vec = _plan(p, lds, lenv, var, vmax, pts, T)
        if (nbytes:=0 if o17 else H * (W + PAD_BYTES // p.dtype.itemsize) * p.dtype.itemsize * 2) > budget:
          raise _Skip(f"{p.arg.slot}: shared memory {nbytes} B over budget {budget} B")
      except _Skip:
        if not small: raise
        unstaged.append(p.arg.slot)
        continue
      budget -= nbytes
      base.append((p, lds, b0, H, W, R, coef, vec))
    if o17 and len(base) != 2: raise _Skip("mode 3 requires two staged operands")
    if not base: raise _Skip("no operand to stage")
    # mode 2 is a plain padded double buffer (its budget is checked per operand above)
    KG, S, plans = _try_kgroup(base, prod(Ks), T, budget, max(1, TC_CTA_KGROUP.value), TC_CTA_STAGES.value, True) if o17 else \
                   _try_kgroup(base, prod(Ks), T, 1 << 30, 1, 2, False)
    plans_all += plans
    K_blk = prod(Ks) // KG
    r_blk = (r >> _sconst(KG.bit_length() - 1)) if KG > 1 else r
    r_sub = (r & _sconst(KG - 1)) if KG > 1 else None

    # match ldmatrix fragments against the per-K16 box (H0, W0)
    plan_map = {p: (b0, H0, W0, R) for p, _, b0, H0, W0, _, _, R, *_ in plans}
    ldm_matched = _match_ldm_fragments(nest_w, plan_map, lenv, zero_env, lsp, lsz) if o17 else {}
    ldm_loads = {e if e.op is Ops.LOAD else e.src[0] for info in ldm_matched.values() for e in info["frag"].src}

    zero = {v: _sconst(0) for v in var}
    bufs = []
    buf_map: dict[UOp, tuple[int, int, int, int, tuple[int, int, int, int]|None, str|None, int]] = {}
    for p, lds, b0, H0, W0, H, W, R, coef, vec, pad, swiz, stage, k_axis, step in plans:
      buf = UOp(Ops.BUFFER, src=(UOp.const(stage * S, dtypes.weakint),), arg=ParamArg(slot, p.dtype, addrspace=AddrSpace.LOCAL))
      slot += 1
      buf_map[p] = (stage, W, pad, vec, swiz, k_axis, step)
      wv = W // vec
      copies = [(_simp(row * _sconst(R) + cv * _sconst(vec)), _smem_chunk_off(row, cv, W, pad, vec, swiz)) for i in range(H * W // vec // T)
                for ch in [tid + _sconst(i * T) if i else tid] for row, cv in [(ch // _sconst(wv), ch % _sconst(wv)) if H > 1 else (_sconst(0), ch)]]
      def gaddr(kv:list[UOp], goff:UOp, b0=b0, coef=coef) -> UOp:
        ret = _sconst(b0)
        for x, c in zip(gsp + kv, coef):
          if c: ret = ret + x * _sconst(c)
        return ret + goff
      repl_off = []
      for ld, n in lds:
        if ld in ldm_loads: continue
        s = ld.src[0].src[1].substitute(zero) - _sconst(b0)
        row_l, col_l = (s // _sconst(R), s % _sconst(R)) if H > 1 else (_sconst(0), s)
        if r_sub is not None and H > 1 and _can_hoist_ksub(W, vec, swiz, k_axis, step):
          off_b = _smem_elem_off(row_l, col_l, H, W, pad, swiz)
          if k_axis == "col": off_l = (off_b ^ (r_sub << _sconst(step.bit_length() - 1))) if swiz is not None else (off_b + r_sub * _sconst(step))
          else: off_l = off_b + r_sub * _sconst(step * (swiz[3] if swiz is not None else (W + pad)))
          repl_off.append((ld, n, off_l))
          continue
        if r_sub is not None:
          if k_axis == "col": col_l = col_l + r_sub * _sconst(step)
          elif k_axis == "row": row_l = row_l + r_sub * _sconst(step)
        repl_off.append((ld, n, _smem_elem_off(row_l, col_l, H, W, pad, swiz)))
      bufs.append((p, buf, stage, copies, gaddr, repl_off))

    # S-stage cp.async pipeline. The prologue fills stages 0..S-2. Each step waits for its own copies of tile t, then barriers:
    # tile t is visible to the CTA and every thread is done reading the stage refilled next. It issues tile t+S-1 into that stage,
    # commits, and the fragment loads read stage t%S. KG > 1 groups KG K16 steps into one tile, refilled once per KG steps.
    sm1 = _sconst(S - 1)
    if len(ks) == 1: knext = [(r_blk < _sconst(K_blk - (S - 1))).where(r_blk + sm1, r if S == 2 and KG == 1 else _sconst(K_blk - 1))]
    else:
      ko, ki = ks
      more = ki < _sconst(Ks[1] - 1)
      knext = [more.where(ko, (ko < _sconst(Ks[0] - 1)).where(ko + sm1, ko)), more.where(ki + sm1, _sconst(0))]
    t = r_blk if len(ks) == 1 else ks[0] * _sconst(Ks[1]) + ks[1]
    nat = UOp.native(_ISSUE, fmt=True)
    commit0: UOp|None = None
    for st in range(S - 1):
      kv = [_sconst(min(st, K_blk - 1))] + [_sconst(0)] * (len(ks) - 1)
      commit0 = UOp.native(_COMMIT, fmt=True).call(*[nat.call((buf if commit0 is None else buf.after(commit0)).index(
        _sconst(st * stage) + soff if st else soff), p.index(gaddr(kv, goff))) for p, buf, stage, copies, gaddr, _ in bufs for goff, soff in copies])
    assert commit0 is not None
    nxt, cur = [(x & sm1) if S & (S - 1) == 0 else x % _sconst(S) for x in (t + sm1, t)]
    if r_sub is None:
      bar = UOp(Ops.BARRIER, src=(UOp.native(_WAIT.format(n=S - 2), fmt=True).call(r),))
      deps: tuple[UOp, ...] = (bar, UOp.native(_COMMIT, fmt=True).call(*[nat.call(buf.after(bar).index(nxt * _sconst(stage) + soff),
        p.index(gaddr(knext, goff))) for p, buf, stage, copies, gaddr, _ in bufs for goff, soff in copies]))
    else:
      args = [x for p, buf, stage, copies, gaddr, _ in bufs for goff, soff in copies
              for x in (buf.index(nxt * _sconst(stage) + soff), p.index(gaddr(knext, goff)))]
      lines = ["if (!({0})) {{", f'  asm volatile("cp.async.wait_group {S - 2};\\n" ::: "memory");', "  __syncthreads();"]
      lines += ["  " + _ISSUE.replace("{1}", f"{{{2 + 2 * ci}}}").replace("{0}", f"{{{1 + 2 * ci}}}") for ci in range(len(args) // 2)]
      deps = (UOp.native("\n".join(lines + ["  " + _COMMIT, "}}"]), fmt=True).call(r_sub, *args),)
    br_map: dict[UOp, UOp] = {}
    for p, buf, stage, _, _, repl_off in bufs:
      br_map[p] = br = buf.after(*deps)
      for ld, n, off in repl_off:
        o2 = cur * _sconst(stage) + off
        repl[ld] = br.index(o2).load() if ld.src[0].op is Ops.INDEX else vshrink(br, o2, n).load()
    rsub[ks[0]] = ks[0].replace(src=(ks[0].src[0].after(commit0),))
    if not ldm_matched: continue

    # ldmatrix.m8n8.x4 / .x2 for the verified WMMA operand fragments
    def ldm_args(p:UOp, row_u:UOp, col_u:UOp) -> tuple[UOp, UOp]:
      stage, W, pad, vec, swiz, k_axis, step = buf_map[p]
      stage_off = cur * _sconst(stage)
      if r_sub is not None and _can_hoist_ksub(W, vec, swiz, k_axis, step):
        off = _smem_chunk_off(row_u, col_u >> _sconst(3), W, pad, vec, swiz)
        if k_axis == "col": return br_map[p], stage_off + ((off ^ (r_sub << _sconst(step.bit_length() - 1))) if swiz is not None else
                                                           (off + r_sub * _sconst(step)))
        return br_map[p], (stage_off + r_sub * _sconst(step * (swiz[3] if swiz is not None else (W + pad)))) + off
      if r_sub is not None:
        if k_axis == "col": col_u = _simp(col_u + r_sub * _sconst(step))
        elif k_axis == "row": row_u = _simp(row_u + r_sub * _sconst(step))
      return br_map[p], stage_off + _smem_chunk_off(row_u, col_u >> _sconst(3), W, pad, vec, swiz)
    def ldm(fn:str, n:int, info:dict, lane) -> UOp:
      nat = UOp.native(f"{fn}<{_vt(dt:=info['frag'].dtype, n)}>({{0}}, {{1}})", shape=(n,), dtype=dt, fmt=True)
      return nat.call(*ldm_args(info["p"], *lane(info["r0_u"], info["c0_u"])))
    # per-lane row/col of the 8x8 matrix addresses: X = four 8x8 down two 16-row halves, Y = 8 rows x 16 cols, x2 / x2.trans
    L = lsp[0]
    def lo(m:int) -> UOp: return L & _sconst(m)
    hi4, b3 = (L >> _sconst(4)) << _sconst(3), ((L >> _sconst(3)) & _sconst(1)) << _sconst(3)
    def X(r0, c0): return _simp(r0 + lo(15)), _simp(c0 + hi4)
    def Y(r0, c0): return _simp(r0 + lo(7) + hi4), _simp(c0 + b3)
    def X2(r0, c0): return _simp(r0 + lo(7)), _simp(c0 + b3)
    def X2T(r0, c0): return _simp(r0 + lo(15)), _simp(c0)
    # A fragments (8 elems) -> x4[.trans]
    a_infos = [info for info in ldm_matched.values() if info["kind"] == "a"]
    a_calls = [ldm("__ldm_x4_trans" if i["trans"] else "__ldm_x4", 8, i, Y if i["trans"] else X) for i in a_infos]
    a_frag_idx = {i["frag"]: j for j, i in enumerate(a_infos)}
    repl.update(zip(a_frag_idx, a_calls))
    # B fragments (4 elems): greedily pair adjacent (+8 in N) into ONE x4[.trans], remainder -> x2[.trans]
    b_frags = sorted([info for info in ldm_matched.values() if info["kind"] == "b"],
                     key=lambda d: (d["p"].arg.slot, int(d["trans"]), int(d["r0"][0]), int(d["c0"][0])))
    b_calls: list[UOp] = []
    used_b: set[UOp] = set()
    for i, bf in enumerate(b_frags):
      if bf["frag"] in used_b: continue
      tr, dt = bf["trans"], bf["frag"].dtype
      used_b.add(bf["frag"])
      pt = next((b for b in b_frags[i+1:] if b["frag"] not in used_b and b["p"] is bf["p"] and b["trans"] == tr and
                 np.array_equal(b["r0"], bf["r0"] + (0 if tr else 8)) and np.array_equal(b["c0"], bf["c0"] + (8 if tr else 0))), None)
      if pt is None:
        repl[bf["frag"]] = c_u = ldm("__ldm_x2_trans" if tr else "__ldm_x2", 4, bf, X2T if tr else X2)
        b_calls.append(c_u)
        n_x2 += 1
        continue
      used_b.add(pt["frag"])
      b_calls.append(pair := ldm("__ldm_x4_trans" if tr else "__ldm_x4", 8, bf, X if tr else Y))
      for f, h in ((bf, "__lo4"), (pt, "__hi4")):
        repl[f["frag"]] = UOp.native(f"{h}<{_vt(dt, 4)}>({{0}})", shape=(4,), dtype=dt, fmt=True).call(pair, inline=True)
    n_x4 += len(a_calls) + len(b_calls) - n_x2
    # schedule: B and A0 before the first WMMA row, A_{i+1} staggered mid-row (hides SMEM latency without an MIO burst)
    if not (a_calls and b_calls): continue
    by_row: dict[int, list[UOp]] = {}
    for w in nest_w:
      if (ai:=a_frag_idx.get(w.src[0])) is not None: by_row.setdefault(ai, []).append(w)
    for ai, rw in by_row.items():
      for idx_w, w in enumerate(rw):
        wdeps = ([a_calls[0], *b_calls] if ai == 0 else []) + a_calls[ai + 1:ai + 2] * (idx_w >= max(1, len(rw) // 2))
        if wdeps: repl[w] = w.replace(src=(repl.get(w.src[0], w.src[0]), repl.get(w.src[1], w.src[1]), w.src[2].after(*wdeps)))

  sink = sink.substitute(repl, name="cta smem loads").substitute(rsub, name="cta smem prologue")
  outer = set(rsub.values())
  ends = [u for u in sink.toposort() if u.op is Ops.END and any(x in outer for x in u.src[1:])]
  sink = sink.replace(src=sink.src + (UOp.native(_WAIT.format(n=0), fmt=True).call(*ends),))

  # 2D Group-M L2 CTA grid swizzle (mode 3, exact bijection on [0, GX) x [0, GY))
  G = min(8, gsz[1]) if o17 and len(gsp) == 2 and gsz[0] >= 2 else 0
  if G >= 2:
    (gx, gy), (GX, GY) = gsp, gsz
    pid = gy * _sconst(GX) + gx
    gid, rem = pid // _sconst(G * GX), pid % _sconst(G * GX)
    if GY % G == 0: swiz_gy, swiz_gx = _simp(gid * _sconst(G) + (rem % _sconst(G))), _simp(rem // _sconst(G))
    else:
      first_gy = gid * _sconst(G)
      cur_g = (first_gy + _sconst(G) <= _sconst(GY)).where(_sconst(G), _sconst(GY) - first_gy)
      swiz_gy, swiz_gx = _simp(first_gy + rem.alu(Ops.TRUNCMOD, cur_g)), _simp(rem.alu(Ops.TRUNCDIV, cur_g))
    ph_x, ph_y = UOp.variable("cta_gx", 0, GX - 1, gx.dtype), UOp.variable("cta_gy", 0, GY - 1, gy.dtype)
    sink = sink.substitute({gx: ph_x, gy: ph_y}, name="cta grid swizzle ph").substitute({ph_x: swiz_gx, ph_y: swiz_gy}, name="cta grid swizzle")

  LAST.clear()
  LAST.update(engaged=True, reason="", mode=3 if o17 else 2, threads=T, stages=S, kgroup=KG, swizzle=o17, ldm_x4=n_x4, ldm_x2=n_x2,
              grid_swizzle=G if G >= 2 else 0, nests=[len(nest) for nest in nests], unstaged=unstaged,
              tiles=[dict(slot=x[0].arg.slot, H=x[5], W=x[6], R=x[7], coef=x[8], swiz=x[11] is not None) for x in plans_all])
  if DEBUG >= 3: print(f"cta_smem: mode {LAST['mode']}, S={S}, KG={KG}, {T} threads, ldm={n_x4}/{n_x2}, tiles {LAST['tiles']}")
  # the index math above was simplified with bare weakint consts: commit them like the rest of the kernel
  sink = graph_rewrite(sink, pm_lower_divmod, name="cta smem divmod")
  return graph_rewrite(sink, pm_cast_const, name="cta smem cast consts", walk=True)
