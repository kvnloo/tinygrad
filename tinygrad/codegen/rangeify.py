import itertools, sys
from dataclasses import dataclass, field, replace
from tinygrad.uop.ops import PatternMatcher, UOp, UPat, GroupOp, Ops, graph_rewrite, KernelInfo, BottomUpGate, resolve, sint, AddrSpace
from tinygrad.uop.ops import AxisType, rewrite_group, SENTINEL, StageOpts
from tinygrad.uop.symbolic import symbolic, invalid_pat
from tinygrad.uop.spec import type_verify, spec_kernel_graph
from tinygrad.codegen.simplify import pm_reduce_simplify
from tinygrad.helpers import dedup, VIZ, SPEC, MAX_KERNEL_BUFFERS, to_tuple
from tinygrad.codegen.prepare import pm_views
from tinygrad.codegen.indexing import apply_movement_op

from tinygrad.dtype import dtypes
from tinygrad.helpers import ContextVar
FUSE_ROW = ContextVar("FUSE_ROW", 1)

sys.setrecursionlimit(10000)

def new_ranges(shape:tuple[sint, ...], rid=itertools.count(1)) -> tuple[UOp, ...]:
  return tuple(UOp.range(sz, -next(rid), AxisType.WEAK) for sz in shape)

def broadcast_ranges(x:UOp, s:UOp, rngs:tuple[UOp, ...]) -> tuple[UOp, ...]:
  if x.op not in GroupOp.Broadcastable: return rngs
  return tuple(UOp.const(0) if sz == 1 else r for sz,r in zip(s.shape, rngs[len(x.shape)-len(s.shape):]))

pm_add_ranges = PatternMatcher([
  (UPat.var("dst").store(UPat.var("src")), lambda dst, src: dst.index(*(r:=new_ranges(dst.shape))).store(src.index(*r)).end(*r)),
  (UPat.var("x").reduce(name="r", allow_any_len=True), lambda r, x: x.reduce(*new_ranges(x.shape[:r.arg[1]]), *r.src[1:], arg=r.arg)),
  (UPat.var("x").stage(name="st", allow_any_len=True),
  lambda st, x: x.index(*(r:=new_ranges(x.shape))).stage(*st.src[1:], *r, arg=st.arg).view_as(st.shape)),
])

pm_push_ranges = PatternMatcher([
  (UPat.var("x").index(name="j", allow_any_len=True).index(name="i", allow_any_len=True), lambda i, j, x: x.index(*j.src[1:], *i.src[1:])),
  (UPat(GroupOp.Elementwise, name="x").index(name="ind", allow_any_len=True),
  lambda ind, x: x.replace(src=tuple(s if s.op is Ops.CONST else s.index(*broadcast_ranges(x, s, ind.src[1:])) for s in x.src))),
  (UPat.var("x").reduce(name="r", allow_any_len=True).index(name="ind", allow_any_len=True),
  lambda ind, r, x: x.index(*(rr:=r.src[1:])[:r.arg[1]], *ind.src[1:]).reduce(*rr, arg=(r.arg[0], 0))),
  (UPat(GroupOp.Movement, name="m", src=(UPat.var("x"),), allow_any_len=True).index(name="ind", allow_any_len=True),
  lambda ind, m, x: x.index(*apply_movement_op(m.op, x.shape, m.marg, ind.src[1:]))),
])

def _stack_select(rcmp:UOp, srcs:list[UOp]) -> UOp:
  # MSB-first bit tree.
  if len(srcs) == 1: return srcs[0]
  half = 1 << ((len(srcs)-1).bit_length()-1)
  return (rcmp % (2*half) < half).where(_stack_select(rcmp, srcs[:half]), _stack_select(rcmp, srcs[half:]))

def convert_stack_to_where(ind:UOp, x:UOp) -> UOp: return _stack_select(ind.src[1], [s.index(*ind.src[2:]) for s in x.src])

def convert_index_to_where(ind:UOp, x:UOp) -> UOp:
  ret = x.src[0].index(*(axes:=apply_movement_op(x.op, x.src[0].shape, x.marg, ind.src[1:]))) if x.op is Ops.PAD else ind
  gates = [r.get_valid() for r in (axes if x.op is Ops.PAD else ind.src[1:])]
  return UOp.const(True).uprod(*gates).where(ret, UOp.const(x.dtype.const(0))) if any(g is not UOp.const(True) for g in gates) else ret

def fold_invalid_after(x:UOp, ind:UOp, e:UOp, i:UOp) -> UOp|None:
  covered = all(r in UOp.sink(*ind.src[1:]).ranges for r in e.src[1:])
  return i if covered and resolve(UOp.const(1).uprod(*[r.src[0] for r in e.src[1:]]).eq(x.numel()), default=False) else None

pm_convert_index_to_where = PatternMatcher([(UPat.var("x").index(name="ind", allow_any_len=True), convert_index_to_where)])

pm_convert_ranges = PatternMatcher([
  (UPat(Ops.STACK, name="x").index(name="ind", allow_any_len=True), convert_stack_to_where),
  (UPat(Ops.PAD, name="x").index(name="ind", allow_any_len=True), convert_index_to_where),
  (UPat.var("x").after(UPat.var("x").index(name="ind", allow_any_len=True).store(invalid_pat).end(allow_any_len=True, name="e"))
  .index(allow_any_len=True), fold_invalid_after)
])

def kernel_boundary(x:UOp) -> bool:
  if x.op is Ops.STAGE: return x.arg is not None and x.arg.addrspace is AddrSpace.GLOBAL and not x.arg.removable
  return x.has_buffer_identity(after_ok=True) or (x.op is Ops.MSTACK and all(s.has_buffer_identity(after_ok=True) for s in x.src))

def call_arg(x:UOp) -> bool:
  if x.op is Ops.RANGE: return x.axis_type is AxisType.DEVICE
  return kernel_boundary(x) or ((p:=x.without_after).op in {Ops.PARAM,Ops.EXTERN} and p.arg.addrspace is AddrSpace.ALU)

def count_uses(tsink:UOp) -> dict[UOp, UOp]:
  uses: dict[UOp, UOp] = {tsink:tsink}
  stages: dict[UOp, UOp] = {}
  for x in reversed(tsink.toposort()):
    if (use:=uses[x]) is SENTINEL and x.op in GroupOp.Elementwise|{Ops.REDUCE,Ops.SHRINK} and not x.is_virtual:
      stages.setdefault(x, x.stage(arg=StageOpts(device=x.device or tsink.device, removable=True)))
    # A kernel, a movement op, or a REDUCE are all distinct uses. If a uop receives >1 distinct use, it gets staged.
    if x in stages or kernel_boundary(x) or x.op is Ops.CALL or x.op in GroupOp.Movement|{Ops.REDUCE} and use is not SENTINEL: use = x
    for s in x.src:
      src_use = SENTINEL if x.op in GroupOp.Broadcastable|{Ops.EXPAND} and x.max_numel() >= 2*s.max_numel() else use
      if uses.setdefault(s, src_use) is not src_use: uses[s] = SENTINEL
    # MSTACK, MSELECT, and custom kernel or program srcs are always materialized. MSTACK and MSELECT srcs drop their views.
    if x.op is Ops.MSTACK or x.op is Ops.MSELECT or x.op is Ops.CALL and (x.body.op is Ops.PROGRAM or isinstance(x.body.arg, KernelInfo)):
      for s in x.src_without_body:
        if not (call_arg(a:=s if x.op is Ops.CALL else s.base) or a.op is Ops.CONST):
          stages[a] = a.stage(arg=StageOpts(device=a.device or tsink.device))
  return {k:v for k,v in stages.items() if not v.arg.removable or k.ndim > 0}

pm_insert_stages = PatternMatcher([
  (UPat(GroupOp.All-{Ops.STAGE}, name="x"), lambda ctx, x: x.replace(src=tuple(ctx.get(s, s) for s in x.src)))
])

def split_graph(src:UOp, device=None) -> UOp:
  src_ranges = [r for r in src.ranges if r.axis_type is not AxisType.DEVICE]
  rngs = new_ranges(tuple(r.src[0] for r in src_ranges))
  st = src.substitute(dict(zip(src_ranges, rngs)), extra_pm=pm_gate_ranges).stage(*rngs, arg=StageOpts(src.device or device))
  return st.index(*src_ranges)

def buffer_limit(d:str|tuple[str, ...]|None) -> int: return MAX_KERNEL_BUFFERS.value or {'WEBGPU':8}.get(str(to_tuple(d)[0]).split(":")[0], 0)

def count_srcs(ctx, op, src):
  buffers, reduce = [], False
  for s in src:
    if kernel_boundary(s) or s.is_variable: buffers.append(s)
    else: buffers, reduce = buffers + ctx[s][0], reduce or ctx[s][1]
  return dedup(buffers), reduce or (op is Ops.REDUCE and buffers)

def count_buffers(ctx, x:UOp):
  buffers, reduce = count_srcs(ctx, x.op, (prev_src:=x.src_without_body))
  if x.op is Ops.STAGE and x.arg is not None and (len(buffers) > 3 or reduce):
    x = x.replace(arg=replace(x.arg, removable=False))
  if x.op in GroupOp.Elementwise|{Ops.STACK} and len(buffers) >= buffer_limit(x.device) > 0:
    x = x.replace(src=tuple(split_graph(s) if s.op in GroupOp.Elementwise|{Ops.STACK} and not s.is_virtual else s for s in x.src))
    buffers, reduce = count_srcs(ctx, x.op, tuple(ss if ss is sp else ss.buf_uop for ss,sp in zip(x.src, prev_src)))
  ctx[x] = (buffers, reduce)
  return x

pm_count_buffers = PatternMatcher([(UPat(GroupOp.All, name="x"), count_buffers)])

def gate_ranges(ctx, x:UOp) -> None:
  if not any(r in ctx for r in x.ranges): raise BottomUpGate()

pm_gate_ranges = PatternMatcher([(UPat(GroupOp.All, name="x"), gate_ranges)])

def stage_to_store(st:UOp) -> UOp|None:
  if st.arg is None or st.arg.addrspace is not AddrSpace.GLOBAL: return None
  if st.arg.device is None: raise RuntimeError("global storage needs a device, give the STAGE one")
  alloc = UOp.alloc(st.shape, st.dtype, device=st.arg.device)
  return alloc.base.after(alloc.index(*(r:=st.src[1:])).store(st.src[0]).end(*r)).view_as(st.shape) if not st.src[0].is_invalid else alloc

def fix_store_hazard(ctx:int, ind:UOp, dst:UOp, src:UOp) -> UOp|None:
  # Fresh ALLOCs inserted via rangeify are never store hazards.  Global STAGES are always inlined or lowered, so we can skip them initially.
  if (alloc:=dst.base).op is Ops.ALLOC and alloc.arg.slot >= ctx: return None
  reads = []
  for r in src.toposort(gate=lambda x: not ((x.op is Ops.STAGE and x.arg is not None and x.arg.addrspace is AddrSpace.GLOBAL) or kernel_boundary(x))):
    if r.op is Ops.INDEX and r.buf_uop is dst.buf_uop: reads.append(r)
  return None if all(r.src[1].get_idx() is ind.src[1].get_idx() for r in reads) else ind.store(split_graph(src, dst.device))

pm_stage_to_store = PatternMatcher([
  (UPat(Ops.STAGE, name="st"), stage_to_store),
  (UPat.var("dst").index(name="ind", allow_any_len=True).store(UPat.var("src")), fix_store_hazard),
  (UPat.var("x").stage(name="st", allow_any_len=True).index(name="ind", allow_any_len=True),
  lambda ind, st, x: x.substitute(dict(zip(st.src[1:], ind.src[1:])), extra_pm=pm_gate_ranges) if st.arg is None or st.arg.removable else ind),
  (UPat(Ops.MSELECT, src=(UPat(Ops.MSTACK, name="mstk"),), name="msel"), lambda msel, mstk: mstk.src[msel.arg]),
  (UPat((Ops.MSELECT,Ops.MSTACK), name="m"), lambda m: m.replace(src=tuple(s.base for s in m.src)).view_as(m.shape))
])

@dataclass
class SplitCtx:
  rids: dict[tuple[AxisType, int], int]
  args: list[UOp] = field(default_factory=list)

def add_arg(ctx, x:UOp) -> UOp|None:
  if not call_arg(x): return None
  ctx.args.append(a:=UOp.variable("_device_num", 0, x.vmax, x.dtype) if x.op is Ops.RANGE else x)
  return a.param_like(slot=len(ctx.args)-1)

def add_range(ctx, r:UOp) -> UOp:
  bound = r.src[0] if r.src[0].op is Ops.CONST else graph_rewrite(r.src[0], pm_kernel, ctx=ctx, walk=True, name="kernel range bound")
  return r.replace(src=(bound,), arg=(r.arg[0], ctx.rids[r.arg]))

pm_kernel = PatternMatcher([(UPat(GroupOp.All, name="x"), add_arg), (UPat(Ops.RANGE, name="r"), add_range)])

def split_kernel(s:UOp) -> UOp|None:
  # Codegen prefers that ranges are ordered and renumbered according to creation order.  Initial ID < 0 => a RANGE inserted by rangeify.
  rargs = [x.arg for x in s.toposort(gate=lambda x: not kernel_boundary(x)) if x.op is Ops.RANGE]
  rids = {arg:i for i,arg in enumerate(sorted(rargs, key=lambda arg: (arg[0], arg[1] < 0, abs(arg[1]))))}
  s = graph_rewrite(s, pm_kernel, ctx=(ctx:=SplitCtx(rids)), bottom_up=True, walk=True, name="kernel")
  return s.end(*sorted([r for r in s.ranges if r.axis_type is not AxisType.DEVICE], key=lambda r: r.arg)).sink(arg=KernelInfo()).call(*ctx.args)

pm_split_kernels = PatternMatcher([
  (UPat((Ops.STORE, Ops.END), name="s"), lambda s: split_kernel(s.src[0] if s.op is Ops.END else s)),
  (UPat(GroupOp.Movement|{Ops.UNSHARD}, src=(UPat.var("x"),), allow_any_len=True), lambda x: x),
])

def remove_invariant_axes(ind, st, x):
  if not (st.arg is None or st.arg.removable): return None
  varying = [r if r in x.ranges else UOp.const(0) for r in st.src[1:]]
  return x.stage(*varying, arg=st.arg).index(*[sr if sr.op is Ops.CONST else ir for ir,sr in zip(ind.src[1:], varying)])

pm_simplify_graph = PatternMatcher([
  (UPat.var("x").stage(name="st", allow_any_len=True).index(name="ind", allow_any_len=True), remove_invariant_axes),
  (UPat(Ops.RESHAPE, src=(UPat(GroupOp.Defines, name="x"), UPat(Ops.STACK, src=()))), lambda x: x),
  (UPat(GroupOp.Defines, name="x", src=(UPat(Ops.STACK, src=()),)), lambda x: x.replace(src=(UOp.const(1),)) if kernel_boundary(x) else None),
  (UPat.var("x").index(), lambda x: x.index(UOp.const(0)) if kernel_boundary(x) else x),
  (invalid_pat.stage(allow_any_len=True).index(allow_any_len=True), lambda i: i),
  (UPat.var("x").store(UPat.var("x")), lambda x: UOp(Ops.NOOP).after(*a.src[1:]) if (a:=x.src[0]).op is Ops.AFTER else UOp(Ops.NOOP)),
])

def fuse_row(sink:UOp) -> UOp|None:
  # Only one observable result, one direct write, and no materialization or alias edges.
  if len(sink.src) != 1 or (a:=sink.src[0]).op is not Ops.AFTER or len(a.src) != 2: return None
  dst, end = a.src
  if dst.op is not Ops.EXTERN or end.op is not Ops.END or len(end.src) not in (2,3) or end.src[0].op is not Ops.STORE: return None
  dev = str(dst.device).split(':')[0]
  if dev not in ('METAL','CUDA','NULL','CPU') or any(r.op is not Ops.RANGE or r.src[0].op is not Ops.CONST for r in end.src[1:]): return None
  store, *rows, col = end.src
  width = int(col.vmax)+1
  if not 1024 <= width <= 14336 or width%1024 or dst.max_numel() > 2**30: return None
  # One CUDA block cannot sustain the bandwidth for more than 32 KiB per input on a single row.
  if dev=="CUDA" and not rows and width*dst.dtype.itemsize>32768: return None
  def at(c): return rows[0]*width+c if rows else c
  if store.src[0] is not dst.index(at(col)) or dst in store.src[1].backward_slice: return None
  ops = store.src[1].toposort()
  if any(u.op is Ops.EXTERN and u.arg.volatile for u in ops): return None
  if any(u.op not in GroupOp.Elementwise|{Ops.INDEX,Ops.RANGE,Ops.EXTERN,Ops.CONST,Ops.REDUCE,Ops.STAGE} for u in ops): return None
  if len(ops)>80 or not 1 <= sum(u.op is Ops.REDUCE for u in ops) <= 2: return None
  if any(u.op is Ops.STAGE and (u.arg is None or not u.arg.removable) for u in ops): return None
  val = graph_rewrite(store.src[1], pm_stage_to_store, ctx=0, bottom_up=True)
  reds = [u for u in val.toposort() if u.op is Ops.REDUCE]
  if any(u.op is Ops.STAGE or u.op is Ops.CAST and u.dtype.itemsize>4 for u in val.toposort()): return None
  if not 1 <= len(reds) <= 2 or any(len(r.src)!=2 or r.arg not in ((Ops.ADD,0),(Ops.MAX,0)) for r in reds): return None
  if len(val.toposort()) > 48 or any(u.dtype not in (dtypes.float,dtypes.half,dtypes.bfloat16) for u in reds): return None
  # Every load must be indexed by exactly the current row and its own column, or a column-only weight.
  full: set[UOp] = set()
  weights: set[UOp] = set()
  for root,c in [(val,col)]+[(r.src[0],r.src[1]) for r in reds]:
    if c.op is not Ops.RANGE or c.src[0] is not col.src[0]: return None
    if set(root.ranges) != {*rows,c}: return None
    loads = [u for u in root.toposort(gate=lambda u:u.op is not Ops.REDUCE) if u.op is Ops.INDEX]
    if not loads or any(len(i.src)!=2 or i.src[0].op is not Ops.EXTERN or i.src[1] not in (at(c),c) for i in loads): return None
    if not any(i.src[1] is at(c) for i in loads): return None
    for i in loads: (full if i.src[1] is at(c) else weights).add(i.src[0])
  if len(full)>1+int(not rows) or len(weights)>1 or any(b.dtype not in (dtypes.float,dtypes.half,dtypes.bfloat16) for b in full|weights): return None
  if any(u.op not in (Ops.ADD,Ops.MUL,Ops.CAST,Ops.EXP2,Ops.RECIP,Ops.SQRT,Ops.CONST,Ops.REDUCE,Ops.INDEX)
         for u in val.toposort(gate=lambda u:u.op is not Ops.INDEX) if u.op is not Ops.RANGE): return None
  # One block per row, four contiguous elements per strip and at most 56 values per thread.
  if dev in ('CUDA','METAL'):
    threads = 512 if dev=='CUDA' and not rows and width>=4096 and width%2048==0 and len(reds)==1 else 256
    lane, warp = UOp.range(32,0,AxisType.LOCAL), UOp.range(threads//32,1,AxisType.LOCAL)
    vec = UOp.range(width//threads,2,AxisType.UPCAST)
    idx = vec//4*(4*threads) + (warp*32+lane)*4 + vec%4
    subs = {col:idx, **{r:r.replace(arg=(AxisType.GLOBAL,0)) for r in rows}}
    for r in reds:
      part = r.src[0].substitute({**subs,r.src[1]:idx})
      subs[r] = part.reduce(vec,lane,warp,arg=r.arg)
    # Evaluate row rsqrt with a single fp16 rounding instead of rounding both sqrt and its reciprocal.
    store = store.replace(src=(store.src[0],val)).substitute(subs)
    store = store.substitute({u:u.src[0].src[0].cast(dtypes.float).alu(Ops.SQRT).alu(Ops.RECIP).cast(u.dtype) for u in store.toposort()
                              if u.op is Ops.RECIP and u.dtype==dtypes.half and u.src[0].op is Ops.SQRT and vec not in u.ranges})
  else: store = store.replace(src=(store.src[0],val))
  if (k:=split_kernel(store)) is None: return None
  return dst.after(k.replace(src=(k.src[0].replace(arg=KernelInfo(name="fused_row",optimized=True)),*k.src[1:]))).sink()

@rewrite_group(new_ctx=False)
def get_kernel_graph(tsink:UOp) -> UOp:
  tsink = graph_rewrite(tsink, pm_insert_stages, ctx=count_uses(tsink), bottom_up=True, name="insert stages")
  tsink = graph_rewrite(tsink, pm_add_ranges+pm_convert_index_to_where, walk=True, name="add ranges")
  tsink = graph_rewrite(tsink, pm_convert_ranges+pm_push_ranges, bottom_up=True, name="push ranges")
  tsink = graph_rewrite(tsink, pm_simplify_graph+pm_views+symbolic+pm_reduce_simplify, name="simplify graph")

  if FUSE_ROW and (fused:=fuse_row(tsink)) is not None: return fused
  tsink = graph_rewrite(tsink, pm_count_buffers, ctx={}, walk=True, name="count buffers")
  tsink = graph_rewrite(tsink, pm_stage_to_store+pm_push_ranges, ctx=next(UOp.unique_num), bottom_up=True, name="stage to store")
  tsink = graph_rewrite(tsink, pm_split_kernels, bottom_up=True, name="split kernels")

  if VIZ: graph_rewrite(tsink, PatternMatcher([]), name="View Kernel Graph")
  if SPEC: type_verify(tsink, spec_kernel_graph)
  return tsink
