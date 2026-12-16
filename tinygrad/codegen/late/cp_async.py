# Play #11: two-stage cp.async (sm_80+) software pipeline for tensor-core reduce loops.
# Runs after pm_range_to_special and before add_control_flow. Opt-in:
#   CP_ASYNC=1  stage only loads that cp.async widens (adjacent even-aligned 2-byte scalar pairs -> one 4-byte copy, the bf16 path).
#               Loads that are already >= 4 bytes gain nothing from per-thread staging (one LDGSTS + one LDS replaces one LDG, and
#               the extra MIO traffic costs more than the hidden latency: measured 0.81-0.93x on A100 f16), so they stay synchronous.
#   CP_ASYNC=2  stage every eligible 4/8/16-byte load too.
#
# For every global load of 4/8/16 bytes (ungated; adjacent even-aligned 2-byte scalar pairs fuse into one 4-byte copy)
# inside the single reduce loop that feeds a WMMA:
#   prologue (before the loop):  cp.async  stage0[tid] <- g[idx(k=0)] ; commit
#   loop body (k):               cp.async  stage[(k+1)&1][tid] <- g[idx(min(k+1, K-1))] ; commit ; wait_group 1
#                                v = lds stage[k&1][tid]            (replaces the original global load)
#   after the loop:              wait_group 0 (drain the last, unused, prefetch)
# The staging slots are private to each thread ([stage][slot][tid] layout, conflict-free), so no
# __syncthreads is needed: RAW is covered by wait_group, and the WAR on stage (k+1)&1 is against this
# thread's own lds from iteration k-1, which precedes the cp.async in program order (asm volatile + "memory").
# On the last iteration the prefetch address is clamped to the current (in-bounds) address, so there are
# no out-of-bounds global reads.
from __future__ import annotations
from tinygrad.uop.ops import UOp, Ops
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.uop.ops import ParamArg
from tinygrad.helpers import CP_ASYNC, prod

def _cvta(p:str) -> str: return f"(unsigned)__cvta_generic_to_shared({p})"
def _issue(nbytes:int) -> UOp:
  cache = "cg" if nbytes == 16 else "ca"  # .cg only supports 16 bytes
  return UOp.native(f'asm volatile("cp.async.{cache}.shared.global [%0], [%1], {nbytes};\\n" :: "r"({_cvta("{0}")}), "l"({{1}}) : "memory");',
                    fmt=True)
_COMMIT = 'asm volatile("cp.async.commit_group;\\n" ::: "memory");'
_WAIT = 'asm volatile("cp.async.wait_group {n};\\n" ::: "memory");'

def cp_async_supported(ren) -> bool:
  arch = getattr(getattr(ren, "target", None), "arch", "") or ""
  if type(ren).__name__ != "CUDARenderer" or not arch.startswith("sm_"): return False
  try: return int(arch[3:].rstrip("a").rstrip("f")) >= 80
  except ValueError: return False

def _load_bytes(ld:UOp) -> tuple[int, int]|None:
  # returns (lanes, nbytes) for LOAD(INDEX(PARAM, idx)) / LOAD(SHRINK(PARAM, idx, n)) from global memory
  if len(ld.src) != 1: return None  # gated loads stay synchronous
  ix = ld.src[0]
  if ix.op not in (Ops.INDEX, Ops.SHRINK) or ix.src[0].op is not Ops.PARAM or ix.src[0].addrspace is not AddrSpace.GLOBAL: return None
  if ix.op is Ops.INDEX:
    if len(ix.src) != 2: return None
    lanes = 1
  else:
    n = ix.src[2]
    while n.op is Ops.CAST: n = n.src[0]
    if n.op is not Ops.CONST: return None
    lanes = int(n.arg)
  nbytes = lanes * ix.src[0].dtype.itemsize
  return (lanes, nbytes) if nbytes in (4, 8, 16) else None

def _cval(u:UOp) -> int|None:
  while u.op is Ops.CAST: u = u.src[0]
  return int(u.arg) if u.op is Ops.CONST else None

def _even(u:UOp) -> bool:
  # conservative structural proof that an integer index is a multiple of 2 (False = unknown)
  while u.op is Ops.CAST: u = u.src[0]
  if (c:=_cval(u)) is not None: return c % 2 == 0
  if u.op is Ops.ADD: return all(_even(x) for x in u.src)
  if u.op is Ops.MUL: return any(_even(x) for x in u.src)
  if u.op is Ops.SHL: return (c:=_cval(u.src[1])) is not None and c >= 1
  return False

def _scalar_root(ld:UOp) -> tuple[tuple, int]|None:
  # ungated 2-byte scalar global LOAD(INDEX(PARAM, root+c)) -> ((param, root), c), only if root is provably even
  if len(ld.src) != 1 or (ix:=ld.src[0]).op is not Ops.INDEX or len(ix.src) != 2: return None
  if ix.src[0].op is not Ops.PARAM or ix.src[0].addrspace is not AddrSpace.GLOBAL or ix.src[0].dtype.itemsize != 2: return None
  idx = ix.src[1]
  if (c:=_cval(idx)) is not None: return (ix.src[0], None), c
  if idx.op is Ops.ADD and (c:=_cval(idx.src[1])) is not None: root = idx.src[0]
  elif idx.op is Ops.ADD and (c:=_cval(idx.src[0])) is not None: root = idx.src[1]
  else: root, c = idx, 0
  return ((ix.src[0], root), c) if _even(root) else None

def _sconst(v:int) -> UOp: return UOp.const(v, dtypes.int32)

def apply_cp_async(sink:UOp, ren) -> UOp:
  if not CP_ASYNC or not cp_async_supported(ren): return sink
  topo = list(sink.toposort())
  wmmas = [u for u in topo if u.op is Ops.WMMA]
  rngs = [u for u in topo if u.op is Ops.RANGE]
  if not wmmas or len(rngs) != 1: return sink  # only the simple single-reduce-loop TC kernel
  r = rngs[0]
  if r.src[0].op is Ops.AFTER: return sink
  kn = r.src[0]
  while kn.op is Ops.CAST: kn = kn.src[0]
  if kn.op is not Ops.CONST or int(kn.arg) < 2: return sink
  K = int(kn.arg)
  specials = sorted([u for u in topo if u.op is Ops.SPECIAL and str(u.arg).startswith("l")], key=lambda u: str(u.arg))
  sizes = []
  for s in specials:
    b = s.src[0]
    while b.op is Ops.CAST: b = b.src[0]
    if b.op is not Ops.CONST: return sink
    sizes.append(int(b.arg))
  nthreads = prod(sizes) if sizes else 1
  tid, stride = None, 1
  for s,sz in zip(specials, sizes):
    term = s if stride == 1 else s * _sconst(stride)
    tid, stride = (term if tid is None else tid + term), stride * sz
  if tid is None: tid = _sconst(0)
  feeding = set()
  for w in wmmas: feeding |= set(w.backward_slice)
  in_loop = [u for u in topo if u.op is Ops.LOAD and u in feeding and r in u.ranges and all(x is r for x in u.ranges)]
  # groups: (first_global_index_uop, lanes, nbytes, [(load, lane_offset or None for a whole vector)])
  groups: list[tuple[UOp, int, int, list[tuple[UOp, int|None]]]] = []
  for u in in_loop:
    if CP_ASYNC.value >= 2 and (lb:=_load_bytes(u)) is not None: groups.append((u.src[0], lb[0], lb[1], [(u, None)]))
  # 2-byte scalars (bf16: stock coalesce does not vectorize it) -> pair adjacent, even-aligned elements into one 4-byte cp.async
  pairs: dict = {}
  for u in in_loop:
    if (rt:=_scalar_root(u)) is not None: pairs.setdefault(rt[0], {})[rt[1]] = u
  for offs in pairs.values():
    for c,u in sorted(offs.items()):
      if c % 2 == 0 and (c+1) in offs:
        groups.append((u.src[0], 2, 4, [(u, 0), (offs[c+1], 1)]))
  cands = groups
  if not cands: return sink
  used_smem = sum(u.dtype.itemsize*int(u.src[0].arg) for u in topo if u.op is Ops.BUFFER and u.addrspace is AddrSpace.LOCAL
                  and u.src[0].op is Ops.CONST)
  budget = ren.shared_max - used_smem
  next_slot = max([u.arg.slot for u in topo if u.op is Ops.BUFFER], default=0) + 1

  one = _sconst(1)
  rnext = (r < _sconst(K-1)).where(r + one, r)
  stage_cur, stage_nxt = r & one, (r + one) & one
  issues0, issues, repl = [], [], {}
  for gix, lanes, nbytes, members in cands:
    dt = gix.src[0].dtype
    sz = 2 * nthreads * lanes
    if sz * dt.itemsize > budget: continue
    budget -= sz * dt.itemsize
    buf = UOp(Ops.BUFFER, src=(UOp.const(sz, dtypes.weakint),), arg=ParamArg(next_slot, dt, addrspace=AddrSpace.LOCAL))
    next_slot += 1
    # NOTE: closures bind buf/gix/lanes by default args (they are called again after this loop)
    def soff(stage:UOp|int, lanes:int=lanes) -> UOp:
      base = tid if isinstance(stage, int) and stage == 0 else (stage if isinstance(stage, UOp) else _sconst(stage)) * _sconst(nthreads) + tid
      return base * _sconst(lanes) if lanes > 1 else base
    def sdst(stage:UOp|int, b:UOp=buf, soff=soff) -> UOp: return b.index(soff(stage))  # the cp.async destination address
    def gidx(ridx:UOp, gix:UOp=gix) -> UOp:
      # two-step substitute through a placeholder: ridx may itself contain r
      ph = UOp.variable("cp_async_k", 0, K-1, r.dtype)
      return gix.replace(src=(gix.src[0], gix.src[1].substitute({r: ph}).substitute({ph: ridx}))+gix.src[2:])
    nat = _issue(nbytes)
    issues0.append(nat.call(sdst(0), gidx(_sconst(0))))
    issues.append((members, nat, buf, soff, sdst, gidx))
  if not issues: return sink
  commit0 = UOp.native(_COMMIT, fmt=True).call(*issues0)
  body_issues = [nat.call(sdst(stage_nxt), gidx(rnext)) for _,nat,_,_,sdst,gidx in issues]
  commit = UOp.native(_COMMIT, fmt=True).call(*body_issues)
  wait = UOp.native(_WAIT.format(n=1), fmt=True).call(commit)
  for members, _, buf, soff, _, _ in issues:
    bw, off = buf.after(wait), soff(stage_cur)
    for ld, j in members:
      if j is not None: repl[ld] = bw.index(off + _sconst(j)).load()                     # one element of a pair
      elif ld.src[0].op is Ops.SHRINK: repl[ld] = UOp(Ops.SHRINK, src=(bw, off, ld.src[0].src[2])).load()  # whole vector
      else: repl[ld] = bw.index(off).load()                                               # one 4-byte scalar

  sink = sink.substitute(repl, name="cp.async smem loads")
  r_new = r.replace(src=(r.src[0].after(commit0),))
  sink = sink.substitute({r: r_new}, name="cp.async prologue")
  ends = [u for u in sink.toposort() if u.op is Ops.END and r_new in u.src[1:]]
  drain = UOp.native(_WAIT.format(n=0), fmt=True).call(*ends)
  return sink.replace(src=sink.src + (drain,))
