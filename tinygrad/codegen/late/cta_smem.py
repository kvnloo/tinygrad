# O13 / O17: cooperative CTA shared-memory tile staging for tensor-core reduce loops (sm_80+ CUDA). Opt-in: TC_CTA_SMEM.
#   TC_CTA_SMEM=1  synchronous: every K step, the CTA threads load A/B K-tiles from global with 16-byte vector loads,
#                  store them to padded shared memory, barrier, then the WMMA fragment loads read shared memory.
#   TC_CTA_SMEM=2  O15 baseline: 2-stage cp.async double buffer with +16B padded SMEM (1 __syncthreads per K step).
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
from tinygrad.helpers import TC_CTA_SMEM, TC_CTA_LDM, TC_CTA_SWIZZLE, TC_CTA_STAGES, TC_CTA_GRID_SWIZZLE, TC_CTA_HOIST_LDM, TC_CTA_KGROUP, DEBUG, prod

# PAD_BYTES: row padding when XOR swizzle is off (keeps 16-byte alignment, spreads fragment rows over all 32 banks)
# VEC_BYTES: cooperative copy width per thread (one LDG.128 / one cp.async.cg)
PAD_BYTES, VEC_BYTES = 16, 16

def cta_smem_supported(ren) -> bool:
  arch = getattr(getattr(ren, "target", None), "arch", "") or ""
  try: return type(ren).__name__ == "CUDARenderer" and arch.startswith("sm_") and int(arch[3:].rstrip("a").rstrip("f")) >= 80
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
  base, n, d = int(f[0]), len(f), np.diff(f)
  W = int(np.argmax(d != 1)) + 1 if (d != 1).any() else n
  if n % W or (R:=int(f[W] - base) if n // W > 1 else W) < W: return None
  want = base + (np.arange((H:=n // W), dtype=np.int64)[:, None] * R + np.arange(W, dtype=np.int64)[None, :]).ravel()
  return (base, H, W, R) if np.array_equal(f, want) else None

# DIV/MOD were already lowered in this kernel; the new index math only divides non-negative values by positive constants
def _lower_divmod(d:UOp, x:UOp, c:UOp) -> UOp|None:
  if (v:=_cval(c)) is None or v <= 0: return None
  if v & (v - 1): return x.alu(Ops.TRUNCMOD if d.op is Ops.MOD else Ops.TRUNCDIV, c)
  return x & _sconst(v - 1) if d.op is Ops.MOD else x >> _sconst(v.bit_length() - 1)
pm_lower_divmod = PatternMatcher([(UPat((Ops.DIV, Ops.MOD), name="d", src=(UPat.var("x"), UPat.var("c"))), _lower_divmod)])

def _sconst(v:int) -> UOp: return UOp.const(v, dtypes.int32)
def _simp(u:UOp) -> UOp: return graph_rewrite(u, symbolic, name="cta_smem index")
def _vt(dt, n:int) -> str: return f"{'half' if dt == dtypes.half else 'nv_bfloat16'}{n}"

def _cvta(p:str) -> str: return f"(unsigned)__cvta_generic_to_shared({p})"
_ISSUE = f'asm volatile("cp.async.cg.shared.global [%0], [%1], {VEC_BYTES};\\n" :: "r"({_cvta("{0}")}), "l"({{1}}) : "memory");'
_COMMIT = 'asm volatile("cp.async.commit_group;\\n" ::: "memory");'
_WAIT = 'asm volatile("cp.async.wait_group {n};\\n" ::: "memory");'

LAST: dict = {}  # last decision, for harnesses/reports: {"engaged": bool, "reason": str, "tiles": [...]}

def _swiz_params(H:int, W:int, vec:int, use_swizzle:bool) -> tuple[int, int, int, int]|None:
  # XOR swizzle over 16B chunks (vec elements): (s_bits, r_shift, mask, row_stride) or None (use +PAD_BYTES)
  if not (use_swizzle and H > 1 and vec == 8 and (wv:=W // vec) >= 2 and (wv & (wv - 1)) == 0): return None
  return ((s:=min(3, wv.bit_length() - 1)), 3 - s, (1 << s) - 1, W)

def _swz(row:UOp, cv:UOp, swiz:tuple[int, int, int, int]) -> UOp:
  # row base + XOR-swizzled 16B chunk (in elements)
  rm = (row >> _sconst(swiz[1])) if swiz[1] else row
  return row * _sconst(swiz[3]) + ((cv ^ (rm & _sconst(swiz[2]))) << _sconst(3))

def _smem_chunk_off(row:UOp, cv:UOp, W:int, pad:int, vec:int, swiz:tuple[int, int, int, int]|None) -> UOp:
  return _simp(row * _sconst(W + pad) + cv * _sconst(vec) if swiz is None else _swz(row, cv, swiz))

def _smem_elem_off(row:UOp, col:UOp, H:int, W:int, pad:int, swiz:tuple[int, int, int, int]|None) -> UOp:
  if H <= 1 or swiz is None: return _simp(col if H <= 1 else row * _sconst(W + pad) + col)
  return _simp(_swz(row, col >> _sconst(3), swiz) + (col & _sconst(7)))

def _can_hoist_ksub(W:int, vec:int, swiz:tuple[int, int, int, int]|None, k_axis:str|None, step:int) -> bool:
  if k_axis == "col": return swiz is None or (step % vec == 0 and (sv:=step // vec) >= 1 and (sv & (sv - 1)) == 0 and (W & (W - 1)) == 0)
  return k_axis == "row" and (swiz is None or step % 8 == 0)

def _kx(off:UOp, r_sub:UOp, swiz, k_axis:str|None, step:int, row_stride:int) -> UOp:
  # hoisted K-sub-step offset: XOR (swizzled col), add (padded col) or add whole rows
  if k_axis != "col": return off + r_sub * _sconst(step * row_stride)
  return (off ^ (r_sub << _sconst(step.bit_length() - 1))) if swiz is not None else (off + r_sub * _sconst(step))

def _stack_elem_idx(e:UOp) -> tuple[UOp, UOp]|None:
  # Extract (PARAM, flat_idx) for a scalar element inside an Ops.STACK feeding WMMA
  if e.op is Ops.LOAD and len(e.src) == 1 and e.src[0].op is Ops.INDEX and len(e.src[0].src) == 2:
    return (e.src[0].src[0], e.src[0].src[1])
  if e.op is Ops.INDEX and len(e.src) == 2 and e.src[0].op is Ops.LOAD and len(e.src[0].src) == 1 and (sh:=e.src[0].src[0]).op is Ops.SHRINK:
    if (off:=_cval(e.src[1])) is not None: return (sh.src[0], sh.src[1] + _sconst(off) if off else sh.src[1])
  return None

def _fit_warp_linear(vals:np.ndarray, warp_sps:list[UOp], warp_szs:list[int]) -> UOp|None:
  # Fit vals[0..n_warps-1] == base + sum(coef_j * warp_sp_j) and verify exact match over every warp
  u, stride, base = _sconst(int(vals[0])), 1, int(vals[0])
  recon, widx = np.full(len(vals), base, dtype=np.int64), np.arange(len(vals), dtype=np.int64)
  for sp, sz in zip(warp_sps, warp_szs):
    if sz > 1 and (c:=int(vals[stride]) - base):
      u, recon = u + (sp if c == 1 else sp * _sconst(c)), recon + c * ((widx // stride) % sz)
    stride *= sz
  return _simp(u) if np.array_equal(recon, vals) else None

def _match_ldm_fragments(wmmas:list[UOp], plan_map:dict[UOp, tuple], lenv:dict[UOp, np.ndarray],
                         zero_env:dict[UOp, np.ndarray], lsp:list[UOp], lsz:list[int]) -> dict[UOp, dict]:
  # Match unique Ops.STACK inputs of m16n8k16 WMMAs to verified ldmatrix.m8n8.x4/.x2 descriptors (with paired B -> x4)
  if not lsz or lsz[0] != 32: return {}
  n_warps, warp_sps, warp_szs = prod(lsz[1:]), lsp[1:], lsz[1:]
  grp, tid4 = (lane:=np.arange(32, dtype=np.int64)) >> 2, lane & 3
  # A (8 elems): m = grp(+8), k = 2*tid4(+1)(+8); B (4 elems) is rows [0, 1, 4, 5] of A: n = grp, k = 2*tid4(+1)(+8)
  exp_a_m, exp_a_k = np.stack([grp, grp, grp + 8, grp + 8] * 2), np.stack([2*tid4 + o for o in (0, 1, 0, 1, 8, 9, 8, 9)])
  env, matched = {**lenv, **zero_env}, {}
  memo: dict[UOp, np.ndarray] = {}
  for frag in dict.fromkeys(s for w in wmmas if w.arg[0] == (8, 16, 16) and w.arg[1] in (dtypes.half, dtypes.bfloat16) for s in w.src[:2]):
    if frag.op is not Ops.STACK or frag.dtype not in (dtypes.half, dtypes.bfloat16) or len(frag.src) not in (4, 8): continue
    elems = [_stack_elem_idx(e) for e in frag.src]
    if any(x is None for x in elems): continue
    if (p:=elems[0][0]) not in plan_map or any(x[0] is not p for x in elems): continue  # type: ignore[index]
    b0, H0, W0, R = plan_map[p]
    if p.dtype != frag.dtype or p.dtype.itemsize != 2 or H0 <= 1 or W0 < 16: continue
    arrs = [(np.broadcast_to(_eval(idx_u, env, memo), (n_warps * 32,)) - b0).reshape(n_warps, 32) for _, idx_u in elems]  # type: ignore[misc]
    rows_a, cols_a, E = np.stack([a // R for a in arrs]), np.stack([a % R for a in arrs]), len(frag.src)
    exp_mn, exp_k, mn_sz = (exp_a_m, exp_a_k, 16) if E == 8 else (exp_a_m[[0, 1, 4, 5]], exp_a_k[[0, 1, 4, 5]], 8)
    for trans in (False, True):
      rd, cd = rows_a - (exp_k if trans else exp_mn)[:, None, :], cols_a - (exp_mn if trans else exp_k)[:, None, :]
      r0, c0 = rd[0, :, 0], cd[0, :, 0]
      if not (np.all(rd == r0[None, :, None]) and np.all(cd == c0[None, :, None])): continue
      h_need, w_need = (16, mn_sz) if trans else (mn_sz, 16)
      if np.any(r0 < 0) or np.any(r0 + h_need > H0) or np.any(c0 < 0) or np.any(c0 + w_need > W0) or np.any(c0 % 8 != 0): continue
      if (r0_u:=_fit_warp_linear(r0, warp_sps, warp_szs)) is None or (c0_u:=_fit_warp_linear(c0, warp_sps, warp_szs)) is None: continue
      matched[frag] = dict(frag=frag, p=p, E=E, trans=trans, r0=r0, c0=c0, r0_u=r0_u, c0_u=c0_u, kind="a" if E == 8 else "b")
      break
  return matched

def _try_kgroup(base_plans:list[tuple], K:int, T:int, budget:int, req_kg:int, req_stages:int, use_swizzle:bool) -> tuple[int, int, list[tuple]]:
  # Try grouping KG in {req_kg, ..., 1} consecutive K-steps into one BK=16*KG SMEM tile (0 extra regs, wider coalescing, fewer barriers)
  for kg in [kg for kg in (4, 2, 1) if kg <= req_kg and (kg == 1 or (K >= 2 * kg and K % kg == 0))]:
    expanded = []
    for p, lds, b0, H0, W0, R, coef, vec in base_plans:
      if kg == 1: H, W, k_axis, step = H0, W0, None, 0
      elif (ck:=coef[-1]) == W0 and W0 * kg <= R and (H0 * W0 * kg // vec) % T == 0: H, W, k_axis, step = H0, W0 * kg, "col", W0
      elif ck == H0 * R and (H0 * kg * W0 // vec) % T == 0: H, W, k_axis, step = H0 * kg, W0, "row", H0
      else: break
      pad = 0 if (swiz:=_swiz_params(H, W, vec, use_swizzle)) is not None else (PAD_BYTES // p.dtype.itemsize)
      expanded.append((p, lds, b0, H0, W0, H, W, R, coef[:-1] + [coef[-1] * kg], vec, pad, swiz, H * (W + pad), k_axis, step))
    else:
      cand_s = [min(req_stages, K // kg)] if req_stages >= 2 else [s for s in (4, 2) if s <= K // kg]
      if (S:=next((s for s in cand_s if sum(x[12] * x[0].dtype.itemsize for x in expanded) * s <= budget), None)) is not None: return kg, S, expanded
  raise _Skip(f"shared memory over budget {budget} B")

def apply_cta_smem(sink:UOp, ren) -> UOp:
  if not TC_CTA_SMEM or not cta_smem_supported(ren): return sink
  global np
  try:
    try: import numpy as np
    except ImportError as e: raise _Skip("numpy is not installed") from e
    if TC_CTA_SMEM.value < 3: return _apply_o16(sink, ren, TC_CTA_SMEM.value)
    return _apply(sink, ren, TC_CTA_SMEM.value)
  except _Skip as e:
    LAST.clear()
    LAST.update(engaged=False, reason=str(e))
    if DEBUG >= 3: print(f"cta_smem: skipped: {e}")
    return sink

def _apply(sink:UOp, ren, mode:int) -> UOp:
  topo = list(sink.toposort())
  wmmas, rngs = [u for u in topo if u.op is Ops.WMMA], [u for u in topo if u.op is Ops.RANGE]
  if not wmmas or len(rngs) != 1: raise _Skip("not a single-reduce-loop WMMA kernel")
  if (r:=rngs[0]).src[0].op is Ops.AFTER: raise _Skip("loop already pipelined")
  if (K:=_cint(r.src[0], "symbolic K loop")) < 2: raise _Skip("trivial K loop")
  specials = [u for u in topo if u.op is Ops.SPECIAL]
  lsp, gsp = [sorted([u for u in specials if str(u.arg).startswith(c)], key=lambda u: str(u.arg)) for c in "lg"]
  if len(lsp) + len(gsp) != len(specials): raise _Skip("unknown special")
  lsz, gsz = [[_cint(s.src[0], "symbolic launch dims") for s in x] for x in (lsp, gsp)]
  T = prod(lsz)
  # every thread id combination, flattened (lsp[0] fastest, matching tid below)
  grids = np.meshgrid(*[np.arange(n, dtype=np.int64) for n in lsz[::-1]], indexing="ij")[::-1] if lsz else []
  lenv = {s: g.ravel() for s, g in zip(lsp, grids)}
  tid, stride = _sconst(0), 1
  for s, n in zip(lsp, lsz): tid, stride = tid + (s if stride == 1 else s * _sconst(stride)), stride * n

  feeding: set[UOp] = set().union(*[w.backward_slice for w in wmmas])
  groups: dict[UOp, list[tuple[UOp, int]]] = {}
  for u in topo:
    if u.op is not Ops.LOAD or u not in feeding or r not in u.ranges: continue
    if (ix:=u.src[0]).op not in (Ops.INDEX, Ops.SHRINK) or ix.src[0].op is not Ops.PARAM or ix.src[0].addrspace is not AddrSpace.GLOBAL: continue
    if len(u.src) != 1 or (ix.op is Ops.INDEX and len(ix.src) != 2): raise _Skip("gated (padded) tensor core load")
    groups.setdefault(ix.src[0], []).append((u, 1 if ix.op is Ops.INDEX else _cint(ix.src[2], "symbolic vector width")))
  if not groups: raise _Skip("no global loads in the reduce loop")

  # probe points over (block ids..., k): origin, unit and max steps per axis, the max corner and 6 seeded random points
  var, vmax = gsp + [r], [n - 1 for n in gsz] + [K - 1]
  def unit(i:int, m:int=1) -> tuple[int, ...]: return tuple(m if j == i else 0 for j in range(len(var)))
  pts = [unit(-1)] + [pt for i, m in enumerate(vmax) if m >= 1 for pt in (unit(i), unit(i, m))] + [tuple(vmax)]
  pts += [tuple(int(rng.integers(0, m + 1)) for m in vmax) for rng in [np.random.default_rng(13)] for _ in range(6)]

  use_swizzle = (use_o17:=mode >= 3) and bool(TC_CTA_SWIZZLE.value)
  budget = ren.shared_max - sum(u.dtype.itemsize * int(_cval(u.src[0]) or 0) for u in topo if u.op is Ops.BUFFER and u.addrspace is AddrSpace.LOCAL)

  base_plans = []
  for p, lds in groups.items():
    vec = VEC_BYTES // p.dtype.itemsize
    def footprint(pt):
      env, memo = {**lenv, **{v: np.asarray(x, dtype=np.int64) for v, x in zip(var, pt)}}, dict[UOp, np.ndarray]()
      return np.unique(np.concatenate([(_eval(ld.src[0].src[1], env, memo)[..., None] + np.arange(n, dtype=np.int64)).ravel() for ld, n in lds]))
    # A fused norm vector stays global. It is too small to partition across all threads.
    if len(f0:=footprint(pts[0])) * p.dtype.itemsize <= SMALL_BYTES: continue
    if (bx:=_box(f0)) is None: raise _Skip(f"{p.arg.slot}: footprint is not a dense 2D box")
    b0, H0, W0, R = bx
    coef = [0 if vmax[i] < 1 else int(footprint(unit(i))[0]) - b0 for i in range(len(var))]
    for pt in pts[1:]:
      if not np.array_equal(footprint(pt), f0 + sum(c * x for c, x in zip(coef, pt))):
        raise _Skip(f"{p.arg.slot}: footprint is not a translation in the block ids / k")
    if W0 % vec or R % vec or b0 % vec or any(c % vec for c in coef): raise _Skip(f"{p.arg.slot}: tile not {VEC_BYTES}-byte aligned")
    if (chunks:=H0 * W0 // vec) % T: raise _Skip(f"{p.arg.slot}: {chunks} 16-byte chunks do not split over {T} threads")
    base_plans.append((p, lds, b0, H0, W0, R, coef, vec))

  if len(base_plans) != 2: raise _Skip("mode 3 requires two staged operands")
  raw_plans: list[tuple[Any, ...]]
  if mode < 3:  # mode 1: synchronous single stage, mode 2: O15 2-stage; both padded, unswizzled, KG=1
    KG, S = 1, mode
    raw_plans = [(p, lds, b0, H0, W0, H0, W0, R, coef, vec, (pd:=PAD_BYTES // p.dtype.itemsize), None, H0 * (W0 + pd), None, 0)
                 for p, lds, b0, H0, W0, R, coef, vec in base_plans]
    if sum(x[12] * x[0].dtype.itemsize for x in raw_plans) * S > budget: raise _Skip(f"shared memory over budget {budget} B")
  else: KG, S, raw_plans = _try_kgroup(base_plans, K, T, budget, max(1, TC_CTA_KGROUP.value), TC_CTA_STAGES.value, use_swizzle)

  K_blk = K // KG
  r_blk, r_sub = (r >> _sconst(KG.bit_length() - 1), r & _sconst(KG - 1)) if KG > 1 else (r, None)
  next_slot = max([u.arg.slot for u in topo if u.op is Ops.BUFFER], default=0) + 1
  zero, zero_env = {v: _sconst(0) for v in var}, {v: np.asarray(0, dtype=np.int64) for v in var}

  # Match ldmatrix fragments against original per-K16 box (H0, W0)
  plan_map = {p: (b0, H0, W0, R) for p, _, b0, H0, W0, *_ in raw_plans}
  ldm_matched = _match_ldm_fragments(wmmas, plan_map, lenv, zero_env, lsp, lsz) if (use_o17 and TC_CTA_LDM.value) else {}
  ldm_covered_loads = {e if e.op is Ops.LOAD else e.src[0] for info in ldm_matched.values() for e in info["frag"].src
                       if e.op is Ops.LOAD or (e.op is Ops.INDEX and e.src[0].op is Ops.LOAD)}

  bufs = []
  buf_map: dict[UOp, tuple[UOp, int, int, int, int, tuple[int, int, int, int]|None, str|None, int]] = {}
  for p, lds, b0, H0, W0, H, W, R, coef, vec, pad, swiz, stage, k_axis, step in raw_plans:
    buf = UOp(Ops.BUFFER, src=(UOp.const(stage * S, dtypes.weakint),), arg=ParamArg(next_slot, p.dtype, addrspace=AddrSpace.LOCAL))
    next_slot += 1
    buf_map[p] = (buf, stage, W, pad, vec, swiz, k_axis, step)
    gbase_g = _sconst(b0)
    for v, c in zip(gsp, coef[:-1]): gbase_g = gbase_g + v * _sconst(c) if c else gbase_g
    # (global, smem) element offsets of each 16-byte chunk this thread copies
    copies = [(_simp(rw * _sconst(R) + cv * _sconst(vec)), _smem_chunk_off(rw, cv, W, pad, vec, swiz)) if H > 1 else ((g:=_simp(ch*_sconst(vec))), g)
              for i in range(H * W // vec // T) for ch in [tid + _sconst(i * T) if i else tid]
              for rw, cv in [(ch // _sconst(W // vec), ch % _sconst(W // vec))]]
    def gaddr(k:UOp, goff:UOp, gbase_g=gbase_g, ck=coef[-1]) -> UOp: return gbase_g + (k * _sconst(ck) if ck else _sconst(0)) + goff
    repl_off = []
    for ld, n in lds:
      if ld in ldm_covered_loads: continue
      s = ld.src[0].src[1].substitute(zero) - _sconst(b0)
      row_l, col_l = (s // _sconst(R), s % _sconst(R)) if H > 1 else (_sconst(0), s)
      if r_sub is not None and H > 1 and _can_hoist_ksub(W, vec, swiz, k_axis, step):
        repl_off.append((ld, n, _kx(_smem_elem_off(row_l, col_l, H, W, pad, swiz), r_sub, swiz, k_axis, step, W + pad)))
        continue
      if r_sub is not None and k_axis == "col": col_l = col_l + r_sub * _sconst(step)
      if r_sub is not None and k_axis == "row": row_l = row_l + r_sub * _sconst(step)
      repl_off.append((ld, n, _smem_elem_off(row_l, col_l, H, W, pad, swiz)))
    bufs.append((p, buf, vec, stage, copies, gaddr, repl_off))

  def vshrink(base:UOp, off:UOp, n:int) -> UOp: return UOp(Ops.SHRINK, src=(base, off, UOp.const(n, dtypes.weakint).cast(dtypes.int32)))
  repl: dict[UOp, UOp] = {}
  prev_commit: UOp|None = None
  cur: UOp|None = None
  if mode >= 2:
    nat, sm1 = UOp.native(_ISSUE, fmt=True), _sconst(S - 1)
    # S == 2, KG == 1 is the exact O15 double buffer (the last step re-fetches r), byte-identical O15 output for mode=2
    rnext_b = (r < _sconst(K - 1)).where(r + sm1, r) if S == 2 and KG == 1 else \
      (r_blk < _sconst(K_blk - (S - 1))).where(r_blk + sm1, _sconst(K_blk - 1))
    for st in range(S - 1):  # prologue: fill stages 0..S-2
      prev_commit = UOp.native(_COMMIT, fmt=True).call(*[nat.call(
        (buf if prev_commit is None else buf.after(prev_commit)).index(_sconst(st * stage) + soff if st else soff),
        p.index(gaddr(_sconst(min(st, K_blk - 1)), goff))) for p, buf, _, stage, copies, gaddr, _ in bufs for goff, soff in copies])
    nxt, cur = ((r_blk + sm1) & _sconst(S - 1), r_blk & _sconst(S - 1)) if (S & (S - 1)) == 0 else ((r_blk + sm1) % _sconst(S), r_blk % _sconst(S))
    if KG == 1:
      bar = UOp(Ops.BARRIER, src=(UOp.native(_WAIT.format(n=S - 2), fmt=True).call(r),))
      deps: tuple[UOp, ...] = (bar, UOp.native(_COMMIT, fmt=True).call(*[
        nat.call(buf.after(bar).index(nxt * _sconst(stage) + soff), p.index(gaddr(rnext_b, goff)))
                                                                         for p, buf, _, stage, copies, gaddr, _ in bufs for goff, soff in copies]))
    else:  # KG > 1: wait + barrier + issue only once per BK=16*KG block, behind a uniform if (!(r & (KG-1)))
      assert r_sub is not None
      copy_args = [a for p, buf, _, stage, copies, gaddr, _ in bufs for goff, soff in copies
                   for a in (buf.index(nxt * _sconst(stage) + soff), p.index(gaddr(rnext_b, goff)))]
      blk = ["if (!({0})) {{", "  " + _WAIT.format(n=S - 2), "  __syncthreads();"] + ["  " + _COMMIT, "}}"]
      blk[3:3] = ["  " + _ISSUE.replace("{1}", f"{{{2 + 2 * ci}}}").replace("{0}", f"{{{1 + 2 * ci}}}") for ci in range(len(copy_args) // 2)]
      deps = (UOp.native("\n".join(blk), fmt=True).call(r_sub, *copy_args),)
  else:
    glds = [(buf, soff, vec, vshrink(p, gaddr(r, goff), vec).load()) for p, buf, vec, _, copies, gaddr, _ in bufs for goff, soff in copies]
    bar1 = UOp(Ops.BARRIER, src=tuple(g for *_, g in glds))
    deps = (UOp(Ops.BARRIER, src=tuple(vshrink(buf.after(bar1), soff, vec).store(g) for buf, soff, vec, g in glds)),)
  for p, buf, _, stage, _, _, repl_off in bufs:
    br = buf.after(*deps)
    for ld, n, off in repl_off:
      o = off if cur is None else cur * _sconst(stage) + off
      repl[ld] = br.index(o).load() if ld.src[0].op is Ops.INDEX else vshrink(br, o, n).load()

  # Emit ldmatrix.m8n8.x4 / .x2 replacements for all verified WMMA operand fragments
  a_calls: list[UOp] = []
  b_calls: list[UOp] = []
  a_frag_idx: dict[UOp, int] = {}
  if ldm_matched:
    lane_u = lsp[0]
    def _ldm_args(p:UOp, row_u:UOp, col_u:UOp) -> tuple[UOp, UOp]:
      buf, stage, W, pad, vec, swiz, k_axis, step = buf_map[p]
      assert cur is not None
      so, br = cur * _sconst(stage), buf.after(*deps)
      if r_sub is not None and _can_hoist_ksub(W, vec, swiz, k_axis, step):
        ob = _smem_chunk_off(row_u, col_u >> _sconst(3), W, pad, vec, swiz)
        return br, so + _kx(ob, r_sub, swiz, k_axis, step, W + pad) if k_axis == "col" else so + r_sub * _sconst(step * (W + pad)) + ob
      if r_sub is not None and k_axis == "col": col_u = _simp(col_u + r_sub * _sconst(step))
      if r_sub is not None and k_axis == "row": row_u = _simp(row_u + r_sub * _sconst(step))
      return br, so + _smem_chunk_off(row_u, col_u >> _sconst(3), W, pad, vec, swiz)
    def _ldm(fn:str, dt, n:int, p:UOp, rc:tuple[UOp, UOp]) -> UOp:
      return UOp.native(f"{fn}<{_vt(dt, n)}>({{0}}, {{1}})", shape=(n,), dtype=dt, fmt=True).call(*_ldm_args(p, *rc))
    # ldmatrix lane -> 8x8 sub-matrix row address patterns: X = 16 rows x 2 column halves, Y = 8 rows x 4 quadrants
    def _lx(r0:UOp, c0:UOp) -> tuple[UOp, UOp]: return _simp(r0 + (lane_u & _sconst(15))), _simp(c0 + ((lane_u >> _sconst(4)) << _sconst(3)))
    def _ly(r0:UOp, c0:UOp) -> tuple[UOp, UOp]:
      return (_simp(r0 + (lane_u & _sconst(7)) + ((lane_u >> _sconst(4)) << _sconst(3))),
              _simp(c0 + (((lane_u >> _sconst(3)) & _sconst(1)) << _sconst(3))))

    # 1. A fragments (8 elems -> ldmatrix.m8n8.x4[.trans])
    for frag, info in ldm_matched.items():
      if info["kind"] != "a": continue
      rc = (_ly if info["trans"] else _lx)(info["r0_u"], info["c0_u"])
      repl[frag] = c_u = _ldm("__ldm_x4" + "_trans" * info["trans"], frag.dtype, 8, info["p"], rc)
      a_frag_idx[frag] = len(a_calls)
      a_calls.append(c_u)

    # 2. B fragments (4 elems): greedily pair adjacent (+8 in N) into ONE ldmatrix.m8n8.x4[.trans], remainder -> x2
    b_frags = sorted([info for info in ldm_matched.values() if info["kind"] == "b"],
                     key=lambda d: (d["p"].arg.slot, int(d["trans"]), int(d["r0"][0]), int(d["c0"][0])))
    used_b: set[UOp] = set()
    for i, bf0 in enumerate(b_frags):
      if bf0["frag"] in used_b: continue
      used_b.add(bf0["frag"])
      p, trans, r0_u, c0_u, dt = bf0["p"], bf0["trans"], bf0["r0_u"], bf0["c0_u"], bf0["frag"].dtype
      partner = next((b1 for b1 in b_frags[i + 1:] if b1["frag"] not in used_b and b1["p"] is p and b1["trans"] == trans and
                      np.array_equal(b1["r0"], bf0["r0"] + (0 if trans else 8)) and np.array_equal(b1["c0"], bf0["c0"] + (8 if trans else 0))), None)
      if partner is not None:
        used_b.add(partner["frag"])
        b_calls.append(pair:=_ldm("__ldm_x4" + "_trans" * trans, dt, 8, p, (_lx if trans else _ly)(r0_u, c0_u)))
        for fr, h in ((bf0, "lo"), (partner, "hi")):
          repl[fr["frag"]] = UOp.native(f"__{h}4<{_vt(dt, 4)}>({{0}})", shape=(4,), dtype=dt, fmt=True).call(pair, inline=True)
      else:
        rc = (_lx(r0_u, c0_u)[0], _simp(c0_u)) if trans else (_simp(r0_u + (lane_u & _sconst(7))), _ly(r0_u, c0_u)[1])
        repl[bf0["frag"]] = c_u = _ldm("__ldm_x2" + "_trans" * trans, dt, 4, p, rc)
        b_calls.append(c_u)

  # Schedule ldmatrix: 0=inline, 1=hoist all before WMMAs, 2=hoist B+A0 and stagger A_{i+1} mid-row (hides SMEM latency w/o MIO burst)
  hoist_mode = TC_CTA_HOIST_LDM.value if use_o17 else 0
  def _dep(w:UOp, *ds:UOp) -> None: repl[w] = w.replace(src=(repl.get(w.src[0], w.src[0]), repl.get(w.src[1], w.src[1]), w.src[2].after(*ds)))
  if (a_calls or b_calls) and hoist_mode == 1:
    for w in wmmas:
      if w.src[0] in repl or w.src[1] in repl: _dep(w, *a_calls, *b_calls)
  elif a_calls and b_calls and hoist_mode == 2:
    by_row: dict[int, list[UOp]] = {}
    for w in wmmas:
      if (ai:=a_frag_idx.get(w.src[0])) is not None: by_row.setdefault(ai, []).append(w)
    for ai, rw in by_row.items():
      for idx_w, w in enumerate(rw):
        nxt_a = [a_calls[ai + 1]] if idx_w >= max(1, len(rw) // 2) and ai + 1 < len(a_calls) else []
        if ds:=([a_calls[0], *b_calls] if ai == 0 else []) + nxt_a: _dep(w, *ds)

  sink = sink.substitute(repl, name="cta smem loads")
  if mode >= 2:  # hang the prologue on the loop bound, drain the last (unused) prefetch after the loop
    assert prev_commit is not None
    sink = sink.substitute({r: (r_new:=r.replace(src=(r.src[0].after(prev_commit),)))}, name="cta smem prologue")
    ends = [u for u in sink.toposort() if u.op is Ops.END and r_new in u.src[1:]]
    sink = sink.replace(src=sink.src + (UOp.native(_WAIT.format(n=0), fmt=True).call(*ends),))

  # 2D Group-M L2 CTA grid swizzle (mode >= 3, exact bijection on [0, GX) x [0, GY))
  if (gs_w:=TC_CTA_GRID_SWIZZLE.value if use_o17 else 0) >= 2 and len(gsp) == 2 and gsz[0] >= 2 and (G:=min(gs_w, gsz[1])) >= 2:
    (gx, gy), (GX, GY) = gsp, gsz
    gid, rem = (pid:=gy * _sconst(GX) + gx) // _sconst(G * GX), pid % _sconst(G * GX)
    if GY % G == 0: swiz_gy, swiz_gx = _simp(gid * _sconst(G) + (rem % _sconst(G))), _simp(rem // _sconst(G))
    else:
      cur_g = ((first_gy:=gid * _sconst(G)) + _sconst(G) <= _sconst(GY)).where(_sconst(G), _sconst(GY) - first_gy)
      swiz_gy, swiz_gx = _simp(first_gy + rem.alu(Ops.TRUNCMOD, cur_g)), _simp(rem.alu(Ops.TRUNCDIV, cur_g))
    ph_x, ph_y = UOp.variable("cta_gx", 0, GX - 1, gx.dtype), UOp.variable("cta_gy", 0, GY - 1, gy.dtype)
    sink = sink.substitute({gx: ph_x, gy: ph_y}, name="cta grid swizzle ph").substitute({ph_x: swiz_gx, ph_y: swiz_gy}, name="cta grid swizzle")
  else: G = 0

  # every B pair is one x4 covering two B fragments: x4 = A calls + pairs, x2 = the unpaired B fragments
  nb = sum(info["kind"] == "b" for info in ldm_matched.values())
  LAST.clear()
  LAST.update(engaged=True, reason="", mode=mode, threads=T, stages=S, kgroup=KG, swizzle=use_swizzle, ldm_x4=len(a_calls) + nb - len(b_calls),
              ldm_x2=2 * len(b_calls) - nb, grid_swizzle=G, tiles=[dict(slot=p.arg.slot, H=H, W=W, R=R, coef=coef, swiz=swiz is not None)
                                                                     for p, _, _, _, _, H, W, R, coef, _, _, swiz, *_ in raw_plans])
  if DEBUG >= 3: print(f"cta_smem: mode {mode}, S={S}, KG={KG}, {T} threads, ldm={LAST['ldm_x4']}/{LAST['ldm_x2']}, gs={G}")
  # the index math above was simplified with bare weakint consts: commit them like the rest of the kernel
  sink = graph_rewrite(sink, pm_lower_divmod, name="cta smem divmod")
  return graph_rewrite(sink, pm_cast_const, name="cta smem cast consts", walk=True)

# O16B supports disjoint and split K nests and leaves small norm operands global.
SMALL_BYTES = 512
def _apply_o16(sink:UOp, ren, mode:int) -> UOp:
  topo = list(sink.toposort())
  wmmas = [u for u in topo if u.op is Ops.WMMA]
  rngs = [u for u in topo if u.op is Ops.RANGE]
  if not wmmas: raise _Skip("no WMMA")
  # K-loop nests: the loops each WMMA runs in, outermost first (a split K axis orders by its RANGE arg)
  nests: list[tuple[UOp, ...]] = []
  for w in wmmas:
    if (wn:=tuple(sorted([x for x in w.ranges if x.op is Ops.RANGE], key=lambda x: x.arg))) not in nests: nests.append(wn)
  flat = [x for nest in nests for x in nest]
  if not all(nests) or len(flat) != len(set(flat)) or set(flat) != set(rngs): raise _Skip("loops are not disjoint WMMA K-loop nests")
  if any(len(nest) > 2 for nest in nests): raise _Skip("K-loop nest deeper than 2")
  for x in rngs:
    if x.src[0].op is Ops.AFTER: raise _Skip("loop already pipelined")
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

  plans_all: list = []
  unstaged: list[int] = []
  repl: dict[UOp, UOp] = {}
  rsub: dict[UOp, UOp] = {}
  used = sum(u.dtype.itemsize * int(_cval(u.src[0]) or 0) for u in topo if u.op is Ops.BUFFER and u.addrspace is AddrSpace.LOCAL)
  st = {"budget": ren.shared_max - used, "slot": max([u.arg.slot for u in topo if u.op is Ops.BUFFER], default=0) + 1}
  for ks in nests:
    plans = _stage_nest(topo, [w for w in wmmas if tuple(sorted([x for x in w.ranges if x.op is Ops.RANGE], key=lambda x: x.arg)) == ks],
                        ks, gsp, gsz, lenv, tid, T, mode, st, repl, rsub, unstaged)
    plans_all += plans
  sink = sink.substitute(repl, name="cta smem loads")
  if mode >= 2:
    sink = sink.substitute(rsub, name="cta smem prologue")
    outer = set(rsub.values())
    ends = [u for u in sink.toposort() if u.op is Ops.END and any(x in outer for x in u.src[1:])]
    sink = sink.replace(src=sink.src + (UOp.native(_WAIT.format(n=0), fmt=True).call(*ends),))
  LAST.clear()
  LAST.update(engaged=True, reason="", mode=mode, threads=T, nests=[len(nest) for nest in nests], unstaged=unstaged,
              tiles=[dict(slot=p.arg.slot, H=H, W=W, R=R, coef=coef) for p, _, _, H, W, R, coef, *_ in plans_all])
  if DEBUG >= 3: print(f"cta_smem: mode {mode}, {T} threads, tiles {LAST['tiles']}")
  # the index math above was simplified with bare weakint consts: commit them like the rest of the kernel
  sink = graph_rewrite(sink, pm_lower_divmod, name="cta smem divmod")
  return graph_rewrite(sink, pm_cast_const, name="cta smem cast consts", walk=True)

def _stage_nest(topo, wmmas, ks, gsp, gsz, lenv, tid, T, mode, st, repl, rsub, unstaged) -> list:
  r = ks[-1]  # the innermost loop steps the K tile
  Ks = [_cint(x.src[0], "symbolic K loop") for x in ks]
  if prod(Ks) < 2: raise _Skip("trivial K loop")
  feeding: set[UOp] = set()
  for w in wmmas: feeding |= set(w.backward_slice)
  # global loads inside the loop that feed the WMMAs, grouped by buffer
  groups: dict[UOp, list[tuple[UOp, int]]] = {}
  for u in topo:
    if u.op is not Ops.LOAD or u not in feeding or r not in u.ranges: continue
    ix = u.src[0]
    if ix.op not in (Ops.INDEX, Ops.SHRINK) or ix.src[0].op is not Ops.PARAM or ix.src[0].addrspace is not AddrSpace.GLOBAL: continue
    if len(u.src) != 1 or (ix.op is Ops.INDEX and len(ix.src) != 2): raise _Skip("gated (padded) tensor core load")
    lanes = 1 if ix.op is Ops.INDEX else _cint(ix.src[2], "symbolic vector width")
    groups.setdefault(ix.src[0], []).append((u, lanes))
  if not groups: raise _Skip("no global loads in the reduce loop")

  # sample points for the translation check: origin, each variable at 1 and at max, and a few seeded random points
  var = gsp + list(ks)
  vmax = [n - 1 for n in gsz] + [n - 1 for n in Ks]
  pts = [tuple(0 for _ in var)]
  for i, m in enumerate(vmax):
    if m >= 1: pts += [tuple(1 if j == i else 0 for j in range(len(var))), tuple(m if j == i else 0 for j in range(len(var)))]
  pts.append(tuple(vmax))
  rng = np.random.default_rng(13)
  pts += [tuple(int(rng.integers(0, m + 1)) for m in vmax) for _ in range(6)]

  plans = []
  for p, lds in groups.items():
    isz = p.dtype.itemsize
    vec, pad = VEC_BYTES // isz, PAD_BYTES // isz
    def footprint(pt, lds=lds):
      env = {**lenv, **{v: np.asarray(x, dtype=np.int64) for v, x in zip(var, pt)}}
      memo: dict = {}
      parts = [(_eval(ld.src[0].src[1], env, memo)[..., None] + np.arange(n, dtype=np.int64)).ravel() for ld, n in lds]
      return np.unique(np.concatenate(parts))
    f0 = footprint(pts[0])
    try:
      if (bx:=_box(f0)) is None: raise _Skip(f"{p.arg.slot}: footprint is not a dense 2D box")
      b0, H, W, R = bx
      coef = []
      for i in range(len(var)):
        coef.append(0 if vmax[i] < 1 else int(footprint(tuple(1 if j == i else 0 for j in range(len(var))))[0]) - b0)
      for pt in pts[1:]:
        shift = sum(c * x for c, x in zip(coef, pt))
        if not np.array_equal(footprint(pt), f0 + shift): raise _Skip(f"{p.arg.slot}: footprint is not a translation in the block ids / k")
      if W % vec or R % vec or b0 % vec or any(c % vec for c in coef): raise _Skip(f"{p.arg.slot}: tile not {VEC_BYTES}-byte aligned")
      chunks = H * W // vec
      if chunks % T: raise _Skip(f"{p.arg.slot}: {chunks} 16-byte chunks do not split over {T} threads")
      stage = H * (W + pad)
      nbytes = stage * isz * (2 if mode >= 2 else 1)
      if nbytes > st["budget"]: raise _Skip(f"{p.arg.slot}: shared memory {nbytes} B over budget {st['budget']} B")
    except _Skip:
      if len(f0) * isz > SMALL_BYTES: raise
      unstaged.append(p.arg.slot)
      continue
    st["budget"] -= nbytes
    plans.append((p, lds, b0, H, W, R, coef, vec, pad, stage))
  if not plans: raise _Skip("no operand to stage")

  zero = {v: _sconst(0) for v in var}
  one = _sconst(1)
  # the next K tile (clamped at the last step: that copy goes to the idle stage and is waited for after the loop)
  if len(ks) == 1: knext = [(r < _sconst(Ks[0] - 1)).where(r + one, r)]
  else:
    o, i = ks
    more = i < _sconst(Ks[1] - 1)
    knext = [more.where(o, (o < _sconst(Ks[0] - 1)).where(o + one, o)), more.where(i + one, _sconst(0))]
  step = r if len(ks) == 1 else ks[0] * _sconst(Ks[1]) + ks[1]
  # per buffer: smem BUFFER, copy list [(global offset fn of k, smem offset)], and the replacement offsets of the loads
  bufs = []
  ng = len(gsp)
  for p, lds, b0, H, W, R, coef, vec, pad, stage in plans:
    buf = UOp(Ops.BUFFER, src=(UOp.const(stage * (2 if mode >= 2 else 1), dtypes.weakint),),
              arg=ParamArg(st["slot"], p.dtype, addrspace=AddrSpace.LOCAL))
    st["slot"] += 1
    gbase_g = _sconst(b0)
    for v, c in zip(gsp, coef[:ng]):
      if c: gbase_g = gbase_g + v * _sconst(c)
    wv = W // vec
    copies = []
    for j in range(H * W // vec // T):
      ch = tid + _sconst(j * T) if j else tid
      row, cv = (ch // _sconst(wv), ch % _sconst(wv)) if H > 1 else (_sconst(0), ch)
      goff = _simp(row * _sconst(R) + cv * _sconst(vec)) if H > 1 else _simp(cv * _sconst(vec))
      soff = _simp(row * _sconst(W + pad) + cv * _sconst(vec)) if H > 1 else _simp(cv * _sconst(vec))
      copies.append((goff, soff))
    def gaddr(kv:list[UOp], goff:UOp, gbase_g=gbase_g, ck=coef[ng:]) -> UOp:
      ret = gbase_g
      for x, c in zip(kv, ck):
        if c: ret = ret + x * _sconst(c)
      return ret + goff
    repl_off = []
    for ld, n in lds:
      s = ld.src[0].src[1].substitute(zero) - _sconst(b0)
      repl_off.append((ld, n, _simp((s // _sconst(R)) * _sconst(W + pad) + s % _sconst(R)) if H > 1 else _simp(s)))
    bufs.append((p, buf, vec, stage, copies, gaddr, repl_off))

  def vshrink(base:UOp, off:UOp, n:int) -> UOp: return UOp(Ops.SHRINK, src=(base, off, UOp.const(n, dtypes.weakint).cast(dtypes.int32)))
  if mode >= 2:
    # cp.async double buffer: prologue copies tile 0 into stage 0. each step: wait(own copies of tile t), barrier (tile t visible
    # to the CTA, and every thread is done reading stage (t+1)&1 from step t-1), issue tile t+1 into stage (t+1)&1, commit, then
    # the fragment loads read stage t&1.
    nat = UOp.native(_ISSUE, fmt=True)
    k0 = [_sconst(0) for _ in ks]
    issues0 = [nat.call(buf.index(soff), p.index(gaddr(k0, goff))) for p, buf, _, _, copies, gaddr, _ in bufs for goff, soff in copies]
    commit0 = UOp.native(_COMMIT, fmt=True).call(*issues0)
    wait = UOp.native(_WAIT.format(n=0), fmt=True).call(r)
    bar = UOp(Ops.BARRIER, src=(wait,))
    nxt, cur = ((step + one) & one), (step & one)
    issues = []
    for p, buf, _, stage, copies, gaddr, _ in bufs:
      bw = buf.after(bar)
      issues += [nat.call(bw.index(nxt * _sconst(stage) + soff), p.index(gaddr(knext, goff))) for goff, soff in copies]
    commit = UOp.native(_COMMIT, fmt=True).call(*issues)
    for p, buf, _, stage, _, _, repl_off in bufs:
      br = buf.after(bar, commit)
      for ld, n, off in repl_off:
        o2 = cur * _sconst(stage) + off
        repl[ld] = br.index(o2).load() if ld.src[0].op is Ops.INDEX else vshrink(br, o2, n).load()
    rsub[ks[0]] = ks[0].replace(src=(ks[0].src[0].after(commit0),))
  else:
    # synchronous: 16-byte global loads -> barrier (WAR vs the previous iteration's fragment loads) -> shared stores -> barrier
    glds = [(buf, soff, vec, vshrink(p, gaddr(list(ks), goff), vec).load()) for p, buf, vec, _, copies, gaddr, _ in bufs for goff, soff in copies]
    bar1 = UOp(Ops.BARRIER, src=tuple(g for *_, g in glds))
    sts = [vshrink(buf.after(bar1), soff, vec).store(g) for buf, soff, vec, g in glds]
    bar2 = UOp(Ops.BARRIER, src=tuple(sts))
    for p, buf, _, _, _, _, repl_off in bufs:
      br = buf.after(bar2)
      for ld, n, off in repl_off: repl[ld] = br.index(off).load() if ld.src[0].op is Ops.INDEX else vshrink(br, off, n).load()
  return plans
