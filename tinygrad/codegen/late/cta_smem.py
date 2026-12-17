# Cooperative CTA shared-memory staging of tensor core operand tiles in the reduce loop (CUDA sm_80+), opt-in with TC_CTA_SMEM.
#   TC_CTA_SMEM=1|2  O16B: each WMMA K loop nest (one loop, or a K axis split in two) gets a 2-stage cp.async double buffer with
#                    +16B padded rows, one __syncthreads per K step.
#   TC_CTA_SMEM=3    O17: one K loop nest (one or two loops) shared by every WMMA, with any number of staged operands (the shared A
#                    and the two B operands of a fused gate*up included): bank-conflict-free XOR-swizzled SMEM, K-slice grouping
#                    (BK=32/64, fewer barriers and wider row coalescing), a multi-stage cp.async.cg pipeline, thread-verified
#                    ldmatrix.sync.aligned.m8n8.x4/.x2 fragment loads (paired B x4, .trans, staggered A prefetch) and a 2D Group-M
#                    L2 CTA grid swizzle.
# In both modes operands too small to split over the CTA (a fused norm vector) stay in global memory.
from __future__ import annotations
from typing import Any, Callable, TYPE_CHECKING
if TYPE_CHECKING: import numpy as np  # numpy is optional for tinygrad: imported lazily, only when the pass runs
from tinygrad.uop.ops import UOp, Ops, ParamArg, graph_rewrite, PatternMatcher, UPat
from tinygrad.uop.symbolic import symbolic
from tinygrad.uop.weak import pm_cast_const
from tinygrad.dtype import dtypes, AddrSpace, DType
from tinygrad.helpers import TC_CTA_SMEM, TC_CTA_LDM, TC_CTA_SWIZZLE, TC_CTA_GRID_SWIZZLE, TC_CTA_STAGES, DEBUG, prod, dedup

PAD_BYTES = 16    # row padding when XOR swizzle is off: keeps 16-byte alignment and spreads fragment rows over all 32 banks
VEC_BYTES = 16    # cooperative copy width per thread (one cp.async.cg)
SMALL_BYTES = 512 # operands with a footprint up to this size may stay in global memory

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
         Ops.CMPEQ: lambda a,b: a == b}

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
  elif u.op is Ops.NEG: r = -_eval(u.src[0], env, memo)
  elif u.op is Ops.WHERE: r = np.where(*[_eval(s, env, memo) for s in u.src])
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
def _lower_divmod(x:UOp, c:UOp) -> UOp|None:
  if (v:=_cval(c)) is None or v <= 0: return None
  if v & (v - 1) == 0: return x >> _sconst(v.bit_length() - 1)
  return x.alu(Ops.TRUNCDIV, c)
def _lower_mod(x:UOp, c:UOp) -> UOp|None:
  if (v:=_cval(c)) is None or v <= 0: return None
  return x & _sconst(v - 1) if v & (v - 1) == 0 else x.alu(Ops.TRUNCMOD, c)
pm_lower_divmod = PatternMatcher([(UPat(Ops.DIV, src=(UPat.var("x"), UPat.var("c"))), _lower_divmod),
                                  (UPat(Ops.MOD, src=(UPat.var("x"), UPat.var("c"))), _lower_mod)])

def _sconst(v:int) -> UOp: return UOp.const(v, dtypes.int32)
def _simp(u:UOp) -> UOp: return graph_rewrite(u, symbolic, name="cta_smem index")

def _cvta(p:str) -> str: return f"(unsigned)__cvta_generic_to_shared({p})"
_ISSUE = f'asm volatile("cp.async.cg.shared.global [%0], [%1], {VEC_BYTES};\\n" :: "r"({_cvta("{0}")}), "l"({{1}}) : "memory");'
_COMMIT = 'asm volatile("cp.async.commit_group;\\n" ::: "memory");'
_WAIT = 'asm volatile("cp.async.wait_group {n};\\n" ::: "memory");'

LDM_TC = {(8, 16, 16): (dtypes.half, dtypes.bfloat16), (8, 16, 32): (dtypes.int8,)}  # WMMA shapes ldmatrix can feed
LAST: dict = {}  # last decision, for tests and reports: {"engaged": bool, "reason": str, "tiles": [...], ...}

def _swiz_params(H:int, W:int, vec:int, use_swizzle:bool) -> tuple[int, int, int, int]|None:
  # XOR swizzle over 16B chunks (vec elements): (s_bits, r_shift, mask, row_stride) or None (use +PAD_BYTES)
  wv = W // vec
  if not (use_swizzle and H > 1 and vec in (8, 16) and wv >= 2 and (wv & (wv - 1)) == 0): return None
  s_bits = min(3, wv.bit_length() - 1)
  return (s_bits, 3 - s_bits, (1 << s_bits) - 1, W)

def _smem_chunk_off(row:UOp, cv:UOp, W:int, pad:int, vec:int, swiz:tuple[int, int, int, int]|None) -> UOp:
  if swiz is None: return _simp(row * _sconst(W + pad) + cv * _sconst(vec))
  _, r_shift, mask, stride = swiz
  rm = (row >> _sconst(r_shift)) if r_shift else row
  return _simp(row * _sconst(stride) + ((cv ^ (rm & _sconst(mask))) << _sconst(vec.bit_length() - 1)))

def _smem_elem_off(row:UOp, col:UOp, H:int, W:int, pad:int, swiz:tuple[int, int, int, int]|None, vec:int=8) -> UOp:
  if H <= 1: return _simp(col)
  if swiz is None: return _simp(row * _sconst(W + pad) + col)
  _, r_shift, mask, stride = swiz
  rm = (row >> _sconst(r_shift)) if r_shift else row
  sh = vec.bit_length() - 1
  return _simp(row * _sconst(stride) + (((col >> _sconst(sh)) ^ (rm & _sconst(mask))) << _sconst(sh)) + (col & _sconst(vec - 1)))

def _can_hoist_ksub(W:int, vec:int, swiz:tuple[int, int, int, int]|None, k_axis:str|None, step:int) -> bool:
  if k_axis == "col":
    if swiz is None: return True
    step_v = step // vec
    return step % vec == 0 and step_v >= 1 and (step_v & (step_v - 1)) == 0 and (W & (W - 1)) == 0
  if k_axis == "row": return swiz is None or step % 8 == 0
  return False

def _staged_off(row:UOp, col:UOp, cur_off:UOp, H:int, tile:tuple, r_sub:UOp|None, chunk:bool) -> UOp:
  # shared memory offset of (row, col) in the current stage. A K-grouped tile adds the K sub-step r_sub: hoisted out of the
  # per-fragment math when the swizzle allows it, else folded into the row or column. chunk: 16B chunk offset for ldmatrix
  W, pad, vec, swiz, k_axis, step = tile
  def off(rw:UOp, cl:UOp) -> UOp:
    return _smem_chunk_off(rw, cl >> _sconst(vec.bit_length() - 1), W, pad, vec, swiz) if chunk else _smem_elem_off(rw, cl, H, W, pad, swiz, vec)
  if r_sub is not None and H > 1 and _can_hoist_ksub(W, vec, swiz, k_axis, step):
    if k_axis == "row": return cur_off + r_sub * _sconst(step * (swiz[3] if swiz is not None else W + pad)) + off(row, col)
    o = off(row, col)
    return cur_off + ((o ^ (r_sub << _sconst(step.bit_length() - 1))) if swiz is not None else o + r_sub * _sconst(step))
  if r_sub is not None and k_axis == "col": col = col + r_sub * _sconst(step)
  if r_sub is not None and k_axis == "row": row = row + r_sub * _sconst(step)
  return cur_off + off(row, col)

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
  # Match unique Ops.STACK inputs of m16n8k16 (f16/bf16) / m16n8k32 (s8) WMMAs to verified ldmatrix.m8n8.x4/.x2 descriptors (with paired B -> x4).
  # plan_map holds each operand's own (base, H, W, row pitch R): two operands of one kernel can have different pitches.
  if not lsz or lsz[0] != 32: return {}
  n_warps = prod(lsz[1:]) if len(lsz) > 1 else 1
  warp_sps, warp_szs = lsp[1:], lsz[1:]
  lane = np.arange(32, dtype=np.int64)
  grp, tid4 = lane >> 2, lane & 3

  env = {**lenv, **zero_env}
  memo: dict[UOp, np.ndarray] = {}
  seen = dedup(s for w in wmmas if w.arg[1] in LDM_TC.get(w.arg[0], ()) for s in w.src[:2])
  matched: dict[UOp, dict] = {}
  for frag in seen:
    ep = 4 // frag.dtype.itemsize  # elements per 32-bit fragment register; a 16B row chunk holds 4*ep elements
    if frag.op is not Ops.STACK or len(frag.src) not in (2*ep, 4*ep): continue
    elems = [_stack_elem_idx(e) for e in frag.src]
    if any(x is None for x in elems): continue
    p = elems[0][0]  # type: ignore[index]
    if p not in plan_map or any(x[0] is not p for x in elems): continue  # type: ignore[index]
    b0, H0, W0, R = plan_map[p]
    E, vec = len(frag.src), 4 * ep
    if p.dtype != frag.dtype or H0 <= 1 or W0 < 2 * vec: continue
    rows_l, cols_l = [], []
    for _, idx_u in elems:  # type: ignore[misc]
      arr = (np.broadcast_to(_eval(idx_u, env, memo), (n_warps * 32,)) - b0).reshape(n_warps, 32)
      rows_l.append(arr // R)
      cols_l.append(arr % R)
    rows_a, cols_a = np.stack(rows_l), np.stack(cols_l)
    r, j = np.arange(E)[:, None] // ep, np.arange(E)[:, None] % ep
    is_a = E == 4 * ep
    exp_mn, exp_k = grp + 8 * (r & 1) * is_a, ep * tid4 + j + vec * (r >> int(is_a))
    mn_sz = 16 if is_a else 8
    for trans in (False, True)[:4 // ep]:  # ldmatrix .trans moves 16-bit elements: none for 8-bit types
      rd = rows_a - (exp_k[:, None, :] if trans else exp_mn[:, None, :])
      cd = cols_a - (exp_mn[:, None, :] if trans else exp_k[:, None, :])
      r0, c0 = rd[0, :, 0], cd[0, :, 0]
      if not (np.all(rd == r0[None, :, None]) and np.all(cd == c0[None, :, None])): continue
      h_need, w_need = (16, mn_sz) if trans else (mn_sz, 2 * vec)
      if np.any(r0 < 0) or np.any(r0 + h_need > H0) or np.any(c0 < 0) or np.any(c0 + w_need > W0): continue
      if np.any(c0 % (8 if trans else vec) != 0): continue
      r0_u, c0_u = _fit_warp_linear(r0, warp_sps, warp_szs), _fit_warp_linear(c0, warp_sps, warp_szs)
      if r0_u is None or c0_u is None: continue
      matched[frag] = dict(frag=frag, p=p, E=E, trans=trans, r0=r0, c0=c0, r0_u=r0_u, c0_u=c0_u, kind="a" if is_a else "b", vec=vec)
      break
  return matched

def _try_kgroup(base_plans:list[tuple], Ki:int, K:int, T:int, budget:int, use_swizzle:bool) -> tuple[int, int, list[tuple]]:
  # Group KG in {4, 2, 1} consecutive inner K steps into one BK=16*KG SMEM tile (0 extra regs, wider coalescing, fewer barriers).
  # KG divides the inner loop, so a K block never straddles a step of the outer loop of a split K axis.
  for kg in (kg for kg in (4, 2, 1) if kg == 1 or (Ki % kg == 0 and K >= 2 * kg)):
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
    if len(expanded) != len(base_plans): continue
    one_bytes = sum(x[12] * x[0].dtype.itemsize for x in expanded)
    stages = (TC_CTA_STAGES.value,) if TC_CTA_STAGES.value else (4, 2)
    if (S:=next((s for s in stages if s <= K // kg and one_bytes * s <= budget), None)) is not None: return kg, S, expanded
  raise _Skip(f"shared memory over budget {budget} B")

def apply_cta_smem(sink:UOp, ren) -> UOp:
  if not TC_CTA_SMEM or not cta_smem_supported(ren): return sink
  global np
  try:
    try: import numpy as np
    except ImportError as e: raise _Skip("numpy is not installed") from e
    return _apply(sink, ren) if TC_CTA_SMEM.value >= 3 else _apply_o16(sink, ren)
  except _Skip as e:
    LAST.clear()
    LAST.update(engaged=False, reason=str(e))
    if DEBUG >= 3: print(f"cta_smem: skipped: {e}")
    return sink

# ** helpers shared by both modes

def _k_nests(topo:list[UOp], wmmas:list[UOp]) -> list[tuple[UOp, ...]]:
  # the K loop nest each WMMA runs in, outermost first (a split K axis orders by its RANGE arg); nests must be disjoint
  nests = dedup(_nest(w) for w in wmmas)
  rngs = [u for u in topo if u.op is Ops.RANGE]
  flat = [x for nest in nests for x in nest]
  if not wmmas or not all(nests) or len(flat) != len(set(flat)) or set(flat) != set(rngs): raise _Skip("loops are not disjoint WMMA K-loop nests")
  if any(len(nest) > 2 for nest in nests): raise _Skip("K-loop nest deeper than 2")
  if any(x.src[0].op is Ops.AFTER for x in rngs): raise _Skip("loop already pipelined")
  return nests
def _nest(w:UOp) -> tuple[UOp, ...]: return tuple(sorted([x for x in w.ranges if x.op is Ops.RANGE], key=lambda x: x.arg))

def _launch(topo:list[UOp]) -> tuple[list[UOp], list[UOp], list[int], list[int], dict[UOp, np.ndarray], UOp]:
  specials = [u for u in topo if u.op is Ops.SPECIAL]
  lsp = sorted([u for u in specials if str(u.arg).startswith("l")], key=lambda u: str(u.arg))
  gsp = sorted([u for u in specials if str(u.arg).startswith("g")], key=lambda u: str(u.arg))
  if len(lsp) + len(gsp) != len(specials): raise _Skip("unknown special")
  lsz, gsz = [_cint(s.src[0], "symbolic launch dims") for s in lsp], [_cint(s.src[0], "symbolic launch dims") for s in gsp]
  # every thread id combination, flattened (lsp[0] fastest, matching tid below)
  grids = np.meshgrid(*[np.arange(n, dtype=np.int64) for n in lsz[::-1]], indexing="ij")[::-1] if lsz else []
  tid, stride = _sconst(0), 1
  for s, n in zip(lsp, lsz): tid, stride = tid + (s if stride == 1 else s * _sconst(stride)), stride * n
  return lsp, gsp, lsz, gsz, {s: g.ravel() for s, g in zip(lsp, grids)}, tid

def _operand_loads(topo:list[UOp], wmmas:list[UOp], r:UOp) -> dict[UOp, list[tuple[UOp, int]]]:
  # global loads inside the innermost K loop that feed the WMMAs, grouped by buffer, with their vector width
  feeding: set[UOp] = set()
  for w in wmmas: feeding |= set(w.backward_slice)
  groups: dict[UOp, list[tuple[UOp, int]]] = {}
  for u in topo:
    if u.op is not Ops.LOAD or u not in feeding or r not in u.ranges: continue
    ix = u.src[0]
    if ix.op not in (Ops.INDEX, Ops.SHRINK) or ix.src[0].op is not Ops.PARAM or ix.src[0].addrspace is not AddrSpace.GLOBAL: continue
    if len(u.src) != 1 or (ix.op is Ops.INDEX and len(ix.src) != 2): raise _Skip("gated (padded) tensor core load")
    groups.setdefault(ix.src[0], []).append((u, 1 if ix.op is Ops.INDEX else _cint(ix.src[2], "symbolic vector width")))
  if not groups: raise _Skip("no global loads in the reduce loop")
  return groups

def _sample_points(vmax:list[int]) -> list[tuple[int, ...]]:
  # points for the translation check: origin, each variable at 1 and at its max, all at max, and a few seeded random points
  n = len(vmax)
  pts = [tuple(0 for _ in vmax)]
  for i, m in enumerate(vmax):
    if m >= 1: pts += [tuple(1 if j == i else 0 for j in range(n)), tuple(m if j == i else 0 for j in range(n))]
  pts.append(tuple(vmax))
  rng = np.random.default_rng(13)
  return pts + [tuple(int(rng.integers(0, m + 1)) for m in vmax) for _ in range(6)]

def _plan_operand(p:UOp, lds:list[tuple[UOp, int]], var:list[UOp], vmax:list[int], lenv:dict, T:int, stage_small:bool) -> tuple|None:
  # (base, H, W, R, coef, vec): the operand's tile is a dense H x W box with row pitch R that translates by coef per unit step of
  # each block id / K loop in var. None: a small operand that stays global (stage_small=False, or its footprint does not stage).
  vec = VEC_BYTES // p.dtype.itemsize
  def footprint(pt:tuple[int, ...]) -> np.ndarray:
    env = {**lenv, **{v: np.asarray(x, dtype=np.int64) for v, x in zip(var, pt)}}
    memo: dict = {}
    return np.unique(np.concatenate([(_eval(ld.src[0].src[1], env, memo)[..., None] + np.arange(n, dtype=np.int64)).ravel() for ld, n in lds]))
  pts = _sample_points(vmax)
  f0 = footprint(pts[0])
  small = len(f0) * p.dtype.itemsize <= SMALL_BYTES
  if small and not stage_small: return None
  try:
    if (bx:=_box(f0)) is None: raise _Skip(f"{p.arg.slot}: footprint is not a dense 2D box")
    b0, H, W, R = bx
    coef = [int(footprint(tuple(int(i == j) for j in range(len(var))))[0]) - b0 if vmax[i] >= 1 else 0 for i in range(len(var))]
    for pt in pts[1:]:
      if not np.array_equal(footprint(pt), f0 + sum(c * x for c, x in zip(coef, pt))):
        raise _Skip(f"{p.arg.slot}: footprint is not a translation in the block ids / k")
    if W % vec or R % vec or b0 % vec or any(c % vec for c in coef): raise _Skip(f"{p.arg.slot}: tile not {VEC_BYTES}-byte aligned")
    if (H * W // vec) % T: raise _Skip(f"{p.arg.slot}: {H * W // vec} 16-byte chunks do not split over {T} threads")
  except _Skip:
    if small: return None
    raise
  return b0, H, W, R, coef, vec

def _smem_buffer(slot:int, dtype:DType, n:int) -> UOp:
  return UOp(Ops.BUFFER, src=(UOp.const(n, dtypes.weakint),), arg=ParamArg(slot, dtype, addrspace=AddrSpace.LOCAL))

def _smem_state(topo:list[UOp], ren) -> tuple[int, int]:
  # (shared memory bytes left, first free buffer slot)
  used = sum(u.dtype.itemsize * int(_cval(u.src[0]) or 0) for u in topo if u.op is Ops.BUFFER and u.addrspace is AddrSpace.LOCAL)
  return ren.shared_max - used, max([u.arg.slot for u in topo if u.op is Ops.BUFFER], default=0) + 1

def _copies(tid:UOp, T:int, H:int, W:int, R:int, vec:int, pad:int, swiz) -> list[tuple[UOp, UOp]]:
  # per thread 16-byte chunks of the tile: (offset in the global tile, offset in the shared stage)
  ret = []
  for j in range(H * W // vec // T):
    ch = tid + _sconst(j * T) if j else tid
    row, cv = (ch // _sconst(W // vec), ch % _sconst(W // vec)) if H > 1 else (_sconst(0), ch)
    ret.append((_simp(row * _sconst(R) + cv * _sconst(vec)), _smem_chunk_off(row, cv, W, pad, vec, swiz)))
  return ret

def _tile_coords(ld:UOp, b0:int, H:int, R:int, zero:dict[UOp, UOp]) -> tuple[UOp, UOp]:
  # (row, col) in the tile of a load, with the block ids and the K loops at 0
  s = ld.src[0].src[1].substitute(zero) - _sconst(b0)
  return (s // _sconst(R), s % _sconst(R)) if H > 1 else (_sconst(0), s)

def _smem_load(br:UOp, ld:UOp, n:int, off:UOp) -> UOp:
  return br.index(off).load() if ld.src[0].op is Ops.INDEX else _vshrink(br, off, n).load()
def _vshrink(base:UOp, off:UOp, n:int) -> UOp: return UOp(Ops.SHRINK, src=(base, off, UOp.const(n, dtypes.weakint).cast(dtypes.int32)))

def _drain(sink:UOp, rsub:dict[UOp, UOp]) -> UOp:
  # hang the prologue copies off each outer K loop, and wait for the last (clamped, idle) prefetch after each loop nest
  sink = sink.substitute(rsub, name="cta smem prologue")
  ends = [u for u in sink.toposort() if u.op is Ops.END and any(x in rsub.values() for x in u.src[1:])]
  return sink.replace(src=sink.src + (UOp.native(_WAIT.format(n=0), fmt=True).call(*ends),))

def _finish(sink:UOp) -> UOp:
  # the index math above was simplified with bare weakint consts: commit them like the rest of the kernel
  sink = graph_rewrite(sink, pm_lower_divmod, name="cta smem divmod")
  return graph_rewrite(sink, pm_cast_const, name="cta smem cast consts", walk=True)

# ** TC_CTA_SMEM=3 (O17)

def _apply(sink:UOp, ren) -> UOp:
  topo = list(sink.toposort())
  wmmas = [u for u in topo if u.op is Ops.WMMA]
  if len(nests:=_k_nests(topo, wmmas)) != 1: raise _Skip("the WMMAs do not share one K loop nest")
  ks = nests[0]
  r = ks[-1]
  Ks = [_cint(x.src[0], "symbolic K loop") for x in ks]
  K, Ki = prod(Ks), Ks[-1]
  if K < 2: raise _Skip("trivial K loop")
  lsp, gsp, lsz, gsz, lenv, tid = _launch(topo)
  T = prod(lsz)
  var, vmax = gsp + list(ks), [n - 1 for n in gsz + Ks]
  budget, slot = _smem_state(topo, ren)
  base_plans = []
  for p, lds in _operand_loads(topo, wmmas, r).items():
    if (plan:=_plan_operand(p, lds, var, vmax, lenv, T, stage_small=False)) is not None: base_plans.append((p, lds, *plan))
  if not base_plans: raise _Skip("no operand to stage")
  use_swizzle = bool(TC_CTA_SWIZZLE.value)
  KG, S, raw_plans = _try_kgroup(base_plans, Ki, K, T, budget, use_swizzle)

  # r_blk counts K blocks of KG inner steps over the whole nest, r_sub is the step inside the block
  K_blk, nI = K // KG, Ki // KG
  r_blk = (r >> _sconst(KG.bit_length() - 1)) if KG > 1 else r
  if len(ks) == 2: r_blk = ks[0] * _sconst(nI) + r_blk
  r_sub = (r & _sconst(KG - 1)) if KG > 1 else None
  zero = {v: _sconst(0) for v in var}

  plan_map = {p: (b0, H0, W0, R) for p, _, b0, H0, W0, _, _, R, *_ in raw_plans}
  ldm_matched = _match_ldm_fragments(wmmas, plan_map, lenv, {v: np.asarray(0, dtype=np.int64) for v in var}, lsp, lsz) if TC_CTA_LDM else {}
  ldm_covered_loads = {e if e.op is Ops.LOAD else e.src[0] for info in ldm_matched.values() for e in info["frag"].src}

  bufs = []
  for p, lds, b0, _, _, H, W, R, coef, vec, pad, swiz, stage, k_axis, step in raw_plans:
    gbase = _sconst(b0)
    for v, c in zip(gsp, coef):
      if c: gbase = gbase + v * _sconst(c)
    # global offset of K block kb: a split K axis walks nI blocks of its inner loop per outer step
    def gaddr(kb:UOp, goff:UOp, gbase=gbase, kc=coef[len(gsp):]) -> UOp:
      if len(kc) == 1: return gbase + kb * _sconst(kc[0]) + goff
      return gbase + (kb // _sconst(nI)) * _sconst(kc[0]) + (kb % _sconst(nI)) * _sconst(kc[1]) + goff
    tile = (W, pad, vec, swiz, k_axis, step)
    loads = [(ld, n, *_tile_coords(ld, b0, H, R, zero)) for ld, n in lds if ld not in ldm_covered_loads]
    bufs.append((p, _smem_buffer(slot, p.dtype, stage * S), stage, _copies(tid, T, H, W, R, vec, pad, swiz), gaddr, H, tile, loads))
    slot += 1

  # multi-stage cp.async pipeline: the prologue fills stages 0..S-2, each K block waits for its own stage, then refills the stage
  # every thread finished reading in the previous block with block +S-1 (clamped at the end, that copy is never read)
  nat, sm1 = UOp.native(_ISSUE, fmt=True), _sconst(S - 1)
  rnext_b = (r_blk < _sconst(K_blk - (S - 1))).where(r_blk + sm1, _sconst(K_blk - 1))
  prev_commit: UOp|None = None
  for st in range(S - 1):
    st_issues = []
    for p, buf, stage, copies, gaddr, *_ in bufs:
      b_use = buf if prev_commit is None else buf.after(prev_commit)
      st_issues += [nat.call(b_use.index(_sconst(st * stage) + soff if st else soff), p.index(gaddr(_sconst(min(st, K_blk - 1)), goff)))
                    for goff, soff in copies]
    prev_commit = UOp.native(_COMMIT, fmt=True).call(*st_issues)
  assert prev_commit is not None
  def ring(x:UOp) -> UOp: return x & sm1 if S & (S - 1) == 0 else x.alu(Ops.TRUNCMOD, _sconst(S))  # ring slot of K block x
  nxt, cur = ring(r_blk + sm1), ring(r_blk)
  if r_sub is None:
    bar = UOp(Ops.BARRIER, src=(UOp.native(_WAIT.format(n=S - 2), fmt=True).call(r),))
    issues = [nat.call(buf.after(bar).index(nxt * _sconst(stage) + soff), p.index(gaddr(rnext_b, goff)))
              for p, buf, stage, copies, gaddr, *_ in bufs for goff, soff in copies]
    sync_deps: tuple[UOp, ...] = (bar, UOp.native(_COMMIT, fmt=True).call(*issues))
  else:
    # the wait, barrier and refill run once per K block, on its first inner step
    copy_args = [x for p, buf, stage, copies, gaddr, *_ in bufs for goff, soff in copies
                 for x in (buf.index(nxt * _sconst(stage) + soff), p.index(gaddr(rnext_b, goff)))]
    blk_lines = ["if (!({0})) {{", f'  asm volatile("cp.async.wait_group {S - 2};\\n" ::: "memory");', "  __syncthreads();"]
    blk_lines += ["  " + _ISSUE.replace("{1}", f"{{{2 + 2*ci}}}").replace("{0}", f"{{{1 + 2*ci}}}") for ci in range(len(copy_args) // 2)]
    blk_lines += ["  " + _COMMIT, "}}"]
    sync_deps = (UOp.native("\n".join(blk_lines), fmt=True).call(r_sub, *copy_args),)
  repl: dict[UOp, UOp] = {}
  br_map: dict[UOp, tuple[UOp, UOp, int, tuple]] = {}
  for p, buf, stage, _, _, H, tile, loads in bufs:
    br_map[p] = (br:=buf.after(*sync_deps), cur * _sconst(stage), H, tile)
    for ld, n, row, col in loads: repl[ld] = _smem_load(br, ld, n, _staged_off(row, col, cur * _sconst(stage), H, tile, r_sub, chunk=False))

  ldm_counts, a_calls, b_calls = _emit_ldmatrix(ldm_matched, br_map, lsp[0] if lsp else None, r_sub, repl)
  # ldmatrix schedule: B and A_0 before the first WMMA of the first row, A_{i+1} staggered mid-row (hides SMEM latency w/o MIO burst)
  if a_calls and b_calls:
    a_idx = {f: i for i, f in enumerate(f for f, info in ldm_matched.items() if info["kind"] == "a")}
    by_row: dict[int, list[UOp]] = {}
    for w in wmmas:
      if w.src[0] in a_idx: by_row.setdefault(a_idx[w.src[0]], []).append(w)
    for ai, rw in by_row.items():
      for idx_w, w in enumerate(rw):
        deps = ([a_calls[0], *b_calls] if ai == 0 else []) + ([a_calls[ai + 1]] if idx_w >= max(1, len(rw) // 2) and ai + 1 < len(a_calls) else [])
        if deps: repl[w] = w.replace(src=(repl.get(w.src[0], w.src[0]), repl.get(w.src[1], w.src[1]), w.src[2].after(*deps)))

  sink = sink.substitute(repl, name="cta smem loads")
  sink = _drain(sink, {ks[0]: ks[0].replace(src=(ks[0].src[0].after(prev_commit),))})
  sink, grid_swizzle = _grid_swizzle(sink, gsp, gsz, TC_CTA_GRID_SWIZZLE.value)
  LAST.clear()
  LAST.update(engaged=True, reason="", mode=3, threads=T, stages=S, kgroup=KG, swizzle=use_swizzle, ldm_x4=ldm_counts[0], ldm_x2=ldm_counts[1],
              grid_swizzle=grid_swizzle, nest=len(ks), tiles=[dict(slot=p.arg.slot, H=H, W=W, R=R, coef=coef, swiz=swiz is not None)
                                                              for p, _, _, _, _, H, W, R, coef, _, _, swiz, *_ in raw_plans])
  if DEBUG >= 3: print(f"cta_smem: mode 3, S={S}, KG={KG}, {T} threads, ldm={ldm_counts}, gs={grid_swizzle}, tiles {LAST['tiles']}")
  return _finish(sink)

def _emit_ldmatrix(ldm_matched:dict[UOp, dict], br_map:dict, lane_u:UOp|None, r_sub:UOp|None,
                   repl:dict[UOp, UOp]) -> tuple[tuple[int, int], list[UOp], list[UOp]]:
  # replace the verified WMMA fragments with ldmatrix.m8n8.x4 / .x2 calls: ((x4 count, x2 count), A calls, B calls)
  a_calls: list[UOp] = []
  b_calls: list[UOp] = []
  n_x2 = 0
  if not ldm_matched or lane_u is None: return (0, 0), a_calls, b_calls
  def vtype(dt:DType, count:int) -> str: return f"{ {dtypes.half: 'half', dtypes.bfloat16: 'nv_bfloat16'}.get(dt, 'signed_char')}{count}"
  def ldm(fn:str, info:dict, row:UOp, col:UOp, count:int) -> UOp:
    br, cur_off, H, tile = br_map[info["p"]]
    count, col = count * info["vec"] // 8, col if "trans" in fn else col * _sconst(info["vec"] // 8)  # 8-bit: 2x elems per 16B row
    args = (br, _staged_off(_simp(info["r0_u"] + row), _simp(info["c0_u"] + col), cur_off, H, tile, r_sub, chunk=True))
    return UOp.native(f"{fn}<{vtype(info['frag'].dtype, count)}>({{0}}, {{1}})", shape=(count,), dtype=info["frag"].dtype, fmt=True).call(*args)
  # lane address patterns: 16 rows x 2 column halves (x4 of a 16x16), or 8 rows x 2 row halves (x4 of two adjacent 8x16 / x2 .trans)
  lo15, hi8 = lane_u & _sconst(15), (lane_u >> _sconst(4)) << _sconst(3)
  lo7, mid8 = lane_u & _sconst(7), ((lane_u >> _sconst(3)) & _sconst(1)) << _sconst(3)

  # 1. A fragments (8 elems -> ldmatrix.m8n8.x4[.trans])
  for info in ldm_matched.values():
    if info["kind"] != "a": continue
    c_u = ldm("__ldm_x4_trans", info, lo7 + hi8, mid8, 8) if info["trans"] else ldm("__ldm_x4", info, lo15, hi8, 8)
    repl[info["frag"]] = c_u
    a_calls.append(c_u)

  # 2. B fragments (4 elems): greedily pair adjacent (+8 in N) into ONE ldmatrix.m8n8.x4[.trans], remainder -> x2
  b_frags = sorted([info for info in ldm_matched.values() if info["kind"] == "b"],
                   key=lambda d: (d["p"].arg.slot, int(d["trans"]), int(d["r0"][0]), int(d["c0"][0])))
  used_b: set[UOp] = set()
  for i, bf0 in enumerate(b_frags):
    if bf0["frag"] in used_b: continue
    used_b.add(bf0["frag"])
    dr, dc = (0, 8) if bf0["trans"] else (8, 0)
    partner = next((b1 for b1 in b_frags[i+1:] if b1["frag"] not in used_b and b1["p"] is bf0["p"] and b1["trans"] == bf0["trans"] and
                    np.array_equal(b1["r0"], bf0["r0"] + dr) and np.array_equal(b1["c0"], bf0["c0"] + dc)), None)
    if partner is not None:
      used_b.add(partner["frag"])
      pair = ldm("__ldm_x4_trans", bf0, lo15, hi8, 8) if bf0["trans"] else ldm("__ldm_x4", bf0, lo7 + hi8, mid8, 8)
      b_calls.append(pair)
      E4, vt4 = bf0["E"], vtype(bf0["frag"].dtype, bf0["E"])
      for half, f in (("__lo4", bf0), ("__hi4", partner)):
        repl[f["frag"]] = UOp.native(f"{half}<{vt4}>({{0}})", shape=(E4,), dtype=f["frag"].dtype, fmt=True).call(pair, inline=True)
    else:
      c_u = ldm("__ldm_x2_trans", bf0, lo15, _sconst(0), 4) if bf0["trans"] else ldm("__ldm_x2", bf0, lo7, mid8, 4)
      repl[bf0["frag"]] = c_u
      b_calls.append(c_u)
      n_x2 += 1
  return (len(a_calls) + len(b_calls) - n_x2, n_x2), a_calls, b_calls

def _grid_swizzle(sink:UOp, gsp:list[UOp], gsz:list[int], width:int) -> tuple[UOp, int]:
  # 2D Group-M L2 CTA grid swizzle: an exact bijection on [0, GX) x [0, GY) that walks groups of G block rows
  if width < 2 or len(gsp) != 2 or min(gsz) < 2: return sink, 0
  (gx, gy), (GX, GY) = gsp, gsz
  G = min(width, GY)
  pid = gy * _sconst(GX) + gx
  gid, rem = pid // _sconst(G * GX), pid % _sconst(G * GX)
  if GY % G == 0: swiz_gy, swiz_gx = _simp(gid * _sconst(G) + (rem % _sconst(G))), _simp(rem // _sconst(G))
  else:
    first_gy = gid * _sconst(G)
    cur_g = (first_gy + _sconst(G) <= _sconst(GY)).where(_sconst(G), _sconst(GY) - first_gy)
    swiz_gy, swiz_gx = _simp(first_gy + rem.alu(Ops.TRUNCMOD, cur_g)), _simp(rem.alu(Ops.TRUNCDIV, cur_g))
  ph_x, ph_y = UOp.variable("cta_gx", 0, GX - 1, gx.dtype), UOp.variable("cta_gy", 0, GY - 1, gy.dtype)
  return sink.substitute({gx: ph_x, gy: ph_y}, name="cta grid swizzle ph").substitute({ph_x: swiz_gx, ph_y: swiz_gy}, name="cta grid swizzle"), G

# ** TC_CTA_SMEM=1|2 (O16B)

def _apply_o16(sink:UOp, ren) -> UOp:
  topo = list(sink.toposort())
  wmmas = [u for u in topo if u.op is Ops.WMMA]
  nests = _k_nests(topo, wmmas)
  _, gsp, lsz, gsz, lenv, tid = _launch(topo)
  T = prod(lsz)
  budget, slot = _smem_state(topo, ren)
  repl: dict[UOp, UOp] = {}
  rsub: dict[UOp, UOp] = {}
  tiles: list[dict] = []
  unstaged: list[int] = []
  nat, one = UOp.native(_ISSUE, fmt=True), _sconst(1)
  for ks in nests:
    r = ks[-1]  # the innermost loop steps the K tile
    Ks = [_cint(x.src[0], "symbolic K loop") for x in ks]
    if prod(Ks) < 2: raise _Skip("trivial K loop")
    var, vmax = gsp + list(ks), [n - 1 for n in gsz + Ks]
    zero = {v: _sconst(0) for v in var}
    bufs = []
    for p, lds in _operand_loads(topo, [w for w in wmmas if _nest(w) == ks], r).items():
      if (plan:=_plan_operand(p, lds, var, vmax, lenv, T, stage_small=True)) is None:
        unstaged.append(p.arg.slot)
        continue
      b0, H, W, R, coef, vec = plan
      pad = PAD_BYTES // p.dtype.itemsize
      stage = H * (W + pad)
      if (nbytes:=2 * stage * p.dtype.itemsize) > budget: raise _Skip(f"{p.arg.slot}: shared memory {nbytes} B over budget {budget} B")
      budget -= nbytes
      gbase = _sconst(b0)
      for v, c in zip(gsp, coef):
        if c: gbase = gbase + v * _sconst(c)
      def gaddr(kv:list[UOp], goff:UOp, gbase=gbase, kc=coef[len(gsp):]) -> UOp:
        for x, c in zip(kv, kc):
          if c: gbase = gbase + x * _sconst(c)
        return gbase + goff
      offs = [(ld, n, _smem_elem_off(*_tile_coords(ld, b0, H, R, zero), H, W, pad, None)) for ld, n in lds]
      bufs.append((p, _smem_buffer(slot, p.dtype, 2 * stage), stage, _copies(tid, T, H, W, R, vec, pad, None), gaddr, offs))
      slot += 1
      tiles.append(dict(slot=p.arg.slot, H=H, W=W, R=R, coef=coef))
    if not bufs: raise _Skip("no operand to stage")
    # the next K tile (clamped at the last step: that copy goes to the idle stage and is waited for after the loop)
    if len(ks) == 1: knext = [(r < _sconst(Ks[0] - 1)).where(r + one, r)]
    else:
      o, i = ks
      more = i < _sconst(Ks[1] - 1)
      knext = [more.where(o, (o < _sconst(Ks[0] - 1)).where(o + one, o)), more.where(i + one, _sconst(0))]
    step = r if len(ks) == 1 else ks[0] * _sconst(Ks[1]) + ks[1]
    # cp.async double buffer: the prologue copies tile 0 into stage 0. each step: wait(own copies of tile t), barrier (tile t visible
    # to the CTA, and every thread is done reading stage (t+1)&1 from step t-1), issue tile t+1 into stage (t+1)&1, commit, then
    # the fragment loads read stage t&1.
    commit0 = UOp.native(_COMMIT, fmt=True).call(*[nat.call(buf.index(soff), p.index(gaddr([_sconst(0)] * len(ks), goff)))
                                                   for p, buf, _, copies, gaddr, _ in bufs for goff, soff in copies])
    bar = UOp(Ops.BARRIER, src=(UOp.native(_WAIT.format(n=0), fmt=True).call(r),))
    nxt, cur = ((step + one) & one), (step & one)
    commit = UOp.native(_COMMIT, fmt=True).call(*[nat.call(buf.after(bar).index(nxt * _sconst(stage) + soff), p.index(gaddr(knext, goff)))
                                                  for p, buf, stage, copies, gaddr, _ in bufs for goff, soff in copies])
    for p, buf, stage, _, _, offs in bufs:
      for ld, n, off in offs: repl[ld] = _smem_load(buf.after(bar, commit), ld, n, cur * _sconst(stage) + off)
    rsub[ks[0]] = ks[0].replace(src=(ks[0].src[0].after(commit0),))
  sink = _drain(sink.substitute(repl, name="cta smem loads"), rsub)
  LAST.clear()
  LAST.update(engaged=True, reason="", mode=2, threads=T, nests=[len(nest) for nest in nests], unstaged=unstaged, tiles=tiles)
  if DEBUG >= 3: print(f"cta_smem: mode 2, {T} threads, tiles {tiles}")
  return _finish(sink)
