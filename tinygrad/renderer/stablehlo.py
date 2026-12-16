from __future__ import annotations
import math, re, struct
from typing import Any, NamedTuple, cast
from tinygrad.dtype import DType, dtypes
from tinygrad.helpers import TPU_EXACT, TPU_PREC
from tinygrad.uop.ops import Ops, UOp, identity_element, graph_rewrite
from tinygrad.uop.symbolic import symbolic, sym
from tinygrad.codegen.decomp.transcendental import xpow_int
from tinygrad.codegen.decomp.op import floordiv_to_idiv, floormod_to_mod, threefry2x32
from tinygrad.renderer import Renderer

# Tensor-level renderer: a kernel AST (RANGE/INDEX/REDUCE/STORE, before codegen) becomes ONE StableHLO function. Every value is a tensor over the
# RANGEs it depends on (sorted by id); binary ops broadcast on demand, REDUCE(ADD, MUL(a,b)) becomes stablehlo.dot_general (the MXU), INDEX with
# an affine contiguous index becomes reshape+transpose, anything else a gather.
TY = {'f32':'f32','bf16':'bf16','f16':'f16','i32':'i32','i64':'i64','i16':'i16','i8':'i8','u8':'ui8','u16':'ui16','u32':'ui32','u64':'ui64',
      'bool':'i1','weakint':'i32','weakfloat':'f32'}
BIN = {Ops.ADD:'add', Ops.MUL:'multiply', Ops.SUB:'subtract', Ops.MAX:'maximum', Ops.FDIV:'divide', Ops.TRUNCDIV:'divide', Ops.DIV:'divide',
       Ops.TRUNCMOD:'remainder', Ops.MOD:'remainder', Ops.XOR:'xor', Ops.OR:'or', Ops.AND:'and', Ops.SHL:'shift_left', Ops.POW:'power'}
CMP = {Ops.CMPLT:'LT', Ops.CMPNE:'NE', Ops.CMPEQ:'EQ'}
UN = {Ops.NEG:'negate', Ops.SQRT:'sqrt', Ops.SIN:'sine'}
def ty(dt:DType) -> str: return TY[dt.name]
def isf(dt:DType) -> bool: return dt.name in ('f32', 'bf16', 'f16', 'weakfloat')
def ixs(axes:tuple, rs) -> str: return ", ".join(str(axes.index(r)) for r in rs)  # positions of rs within axes
def cmpdir(d:str) -> str: return f"comparison_direction = #stablehlo<comparison_direction {d}>"
LN2 = math.log(2)
class V(NamedTuple): n:str; a:tuple; d:DType; c:Any=None  # ssa name, axes (RANGE uops sorted by id), dtype, python value if constant  # noqa: E702

def lit(v, dt:DType) -> str:
  if dt.name == 'bool': return 'true' if v else 'false'
  if dt == dtypes.weakint: return str(dtypes.int32.const(v))
  if not isf(dt): return str(int(dt.const(v)))
  try: b = struct.unpack('<I', struct.pack('<f', float(v)))[0]
  except OverflowError: b = 0x7F800000 if v > 0 else 0xFF800000
  if dt.name == 'bf16': return f"0x{(b + 0x7FFF + ((b >> 16) & 1)) >> 16 & 0xFFFF if (b & 0x7F800000) != 0x7F800000 else b >> 16:04X}"
  if dt.name == 'f16':  # finite values saturate to the f16 range
    return f"0x{struct.unpack('<H', struct.pack('<e', max(-65504., min(65504., float(v))) if v == v and abs(v) != math.inf else float(v)))[0]:04X}"
  return f"0x{b:08X}"

class Lower:
  L:list[str]; memo:dict[UOp, V]; pd:dict[int, set]  # noqa: E702
  def __init__(s, sink:UOp): s.sink, s.L, s.n, s.memo, s.pd = sink, [], 0, {}, {}
  def pt(s, slot, dims) -> str: s.pd.setdefault(slot, set()).add(dims); return f"@P{slot}@"  # param type, fixed once every load is seen  # noqa: E702
  def T(s, a, d) -> str: return "tensor<" + "x".join([str(r.src[0].arg) for r in a] + [ty(d)]) + ">"
  def op(s, name, args, tin, tout, attrs="", region="") -> str:
    s.n += 1; nm = f"%v{s.n}"  # noqa: E702
    s.L.append(f'  {nm} = "stablehlo.{name}"({", ".join(args)}) {region}{"{"+attrs+"}" if attrs else ""} : ({", ".join(tin)}) -> {tout}')
    return nm
  def const(s, val, dt) -> V: return V(s.op('constant', [], [], t:=f"tensor<{ty(dt)}>", f"value = dense<{lit(val, dt)}> : {t}"), (), dt, val)
  def lift(s, v:V, a:tuple, dt=None) -> str:
    dt = dt or v.d
    if v.c is not None and ty(dt) != ty(v.d): v = s.const(v.c, dt)
    elif ty(dt) != ty(v.d): v = V(s.op('convert', [v.n], [s.T(v.a, v.d)], s.T(v.a, dt)), v.a, dt)
    if v.a == a: return v.n
    if not v.a:  # scalar: reshape to [1] then broadcast (empty dense arrays don't parse on every libtpu)
      r1 = s.op('reshape', [v.n], [f"tensor<{ty(dt)}>"], t1:=f"tensor<1x{ty(dt)}>")
      return s.op('broadcast_in_dim', [r1], [t1], s.T(a, dt), "broadcast_dimensions = array<i64: 0>")
    return s.op('broadcast_in_dim', [v.n], [s.T(v.a, dt)], s.T(a, dt), f"broadcast_dimensions = array<i64: {ixs(a, v.a)}>")
  def ax(s, *vs): return tuple(sorted({r for v in vs for r in v.a}, key=lambda r: r.arg[1]))
  def perm(s, v:V, order:tuple) -> V:  # reorder tensor dims
    if v.a == order: return v
    return V(s.op('transpose', [v.n], [s.T(v.a, v.d)], s.T(order, v.d), f"permutation = array<i64: {ixs(v.a, order)}>"), order, v.d)
  def aff(s, u) -> dict|None:  # affine decomposition {RANGE: coeff, None: const}
    if u.is_invalid: return None
    if u.op is Ops.CONST: return {None: int(u.arg)}
    if u.op is Ops.RANGE: return {u: 1}
    if u.op in (Ops.ADD, Ops.MUL) and (a:=s.aff(u.src[0])) is not None and (b:=s.aff(u.src[1])) is not None:
      if u.op is Ops.ADD: return {k: a.get(k, 0) + b.get(k, 0) for k in {*a, *b}}
      for x, y in ((a, b), (b, a)):
        if set(x) <= {None}: return {k: x.get(None, 0) * c for k, c in y.items()}
    return None
  def order(s, idx, numel) -> list|None:  # ranges in stride order if idx is a contiguous row-major tiling of numel elements
    a = s.aff(idx)
    if a is None or a.get(None, 0) != 0: return None
    ts = sorted(((c, r) for r, c in a.items() if r is not None and c != 0), key=lambda t: -t[0]); stride = 1  # noqa: E702
    for c, r in reversed(ts):
      if c != stride: return None
      stride *= r.src[0].arg
    return [r for _, r in ts] if stride == numel else None
  def ev(s, u:UOp) -> V: return s.memo[u] if u in s.memo else s.memo.setdefault(u, s._ev(u))
  def _ev(s, u:UOp) -> V:
    if u.is_invalid: raise NotImplementedError("unresolved invalid index")
    if u.op is Ops.CONST: return s.const(float(u.arg) if isf(u.dtype) else u.arg, u.dtype)
    if u.op is Ops.RANGE: return V(s.op('iota', [], [], s.T((u,), u.dtype), "iota_dimension = 0 : i64"), (u,), u.dtype)
    if u.op is Ops.INDEX: return s.load(u)
    if u.op is Ops.REDUCE: return s.reduce(u)
    if u.op is Ops.CAST: xv = s.ev(u.src[0]); return V(s.lift(xv, xv.a, u.dtype), xv.a, u.dtype)  # noqa: E702
    if u.op is Ops.BITCAST: xv = s.ev(u.src[0]); return V(s.op('bitcast_convert', [xv.n], [s.T(xv.a, xv.d)], s.T(xv.a, u.dtype)), xv.a, u.dtype)  # noqa: E702
    if u.op is Ops.POW and u.dtype in dtypes.ints: return s.ev(cast(UOp, xpow_int(u.src[0], u.src[1], u.dtype)))
    if (dec:={Ops.DIV:floordiv_to_idiv, Ops.MOD:floormod_to_mod, Ops.THREEFRY:threefry2x32}.get(u.op)): return s.ev(dec(*u.src))
    xs = [s.ev(x) for x in u.src]; a = s.ax(*xs); t = s.T(a, u.dtype)  # noqa: E702
    if u.op in CMP:
      td = next((x.d for x in xs if x.d.name not in ('weakint', 'weakfloat')), xs[0].d); cins = [s.lift(x, a, td) for x in xs]  # noqa: E702
      return V(s.op('compare', cins, [s.T(a, td)]*2, s.T(a, u.dtype), cmpdir(CMP[u.op])), a, u.dtype)
    if u.op is Ops.WHERE:
      c, x, y = s.lift(xs[0], a), s.lift(xs[1], a, u.dtype), s.lift(xs[2], a, u.dtype)
      return V(s.op('select', [c, x, y], [s.T(a, xs[0].d), t, t], t), a, u.dtype)
    def ins() -> list[str]: return [s.lift(x, a, u.dtype) for x in xs]
    if u.op in BIN: return V(s.op(BIN[u.op], ins(), [t]*2, t), a, u.dtype)
    if u.op is Ops.SHR: return V(s.op('shift_right_logical' if u.dtype.name[0] == 'u' else 'shift_right_arithmetic', ins(), [t]*2, t), a, u.dtype)
    if u.op is Ops.MULACC: m = s.op('multiply', ins()[:2], [t]*2, t); return V(s.op('add', [m, ins()[2]], [t]*2, t), a, u.dtype)  # noqa: E702
    x, = ins()
    def k(v) -> str: return s.lift(s.const(v, u.dtype), a)
    if u.op in UN: return V(s.op(UN[u.op], [x], [t], t), a, u.dtype)
    if u.op is Ops.RECIP: return V(s.op('divide', [k(1.0), x], [t]*2, t), a, u.dtype)
    if u.op is Ops.EXP2: return V(s.op('exponential', [s.op('multiply', [x, k(LN2)], [t]*2, t)], [t], t), a, u.dtype)  # no native exp2 in StableHLO
    if u.op is Ops.LOG2: return V(s.op('multiply', [s.op('log', [x], [t], t), k(1/LN2)], [t]*2, t), a, u.dtype)
    if u.op is Ops.TRUNC:  # round toward zero
      neg, tb = s.op('compare', [x, k(0.0)], [t]*2, s.T(a, dtypes.bool), cmpdir('LT')), s.T(a, dtypes.bool)
      return V(s.op('select', [neg, s.op('ceil', [x], [t], t), s.op('floor', [x], [t], t)], [tb, t, t], t), a, u.dtype)
    raise NotImplementedError(f"StableHLO renderer: {u.op}")
  def load(s, u:UOp) -> V:
    p, idx = u.src[0], u.src[1]; n = p.src[0].arg; pv = V(f"%p{p.arg.slot}", (), p.dtype)  # noqa: E702
    # The pre-codegen AST encodes padding as WHERE(valid, address, Invalid), sometimes inside address arithmetic.
    if any(v.is_invalid for v in idx.get_idx().backward_slice): idx = graph_rewrite(idx, symbolic, name="lift gates")
    valid = idx.get_valid() & u.src[2] if len(u.src) > 2 else idx.get_valid()
    if valid.op is Ops.CONST and not valid.arg: return s.const(0, p.dtype)
    idx, gate = idx.get_idx(), None if valid.op is Ops.CONST else s.ev(valid); o = s.order(idx, n) if gate is None else None  # noqa: E702
    T1 = s.pt(p.arg.slot, tuple(r.src[0].arg for r in o) if o else None)  # contiguous loads take the param in their own (tiled) shape
    if o is not None:  # an empty order is a scalar: s.T((), dt) is tensor<dt>
      return s.perm(V(s.op('reshape', [pv.n], [T1], s.T(tuple(o), p.dtype)), tuple(o), p.dtype), tuple(sorted(o, key=lambda r: r.arg[1])))
    i = s.ev(idx); a = s.ax(i, *([gate] if gate else [])); tp = s.T(a, p.dtype)  # noqa: E702
    IT = "tensor<" + "x".join([str(r.src[0].arg) for r in a] + ["1xi32"]) + ">"
    ii = s.op('reshape', [s.lift(i, a, dtypes.int32)], [s.T(a, dtypes.int32)], IT)
    g = s.op('gather', [pv.n, ii], [T1, IT], tp, "dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], "
             f"index_vector_dim = {len(a)}>, slice_sizes = array<i64: 1>")
    if gate: g = s.op('select', [s.lift(gate, a), g, s.lift(s.const(0, p.dtype), a)], [s.T(a, gate.d), tp, tp], tp)
    return V(g, a, p.dtype)
  def reduce(s, u:UOp) -> V:
    rr, v, op = u.src[1:], u.src[0], u.arg[0]
    if op not in (Ops.ADD, Ops.MUL, Ops.MAX): raise NotImplementedError((op, u.dtype))
    if not rr: xv = s.ev(v); return V(s.lift(xv, xv.a, u.dtype), xv.a, u.dtype)  # noqa: E702
    def widening(x:UOp) -> bool: return x.op is Ops.CAST and x.dtype == dtypes.float32 and x.src[0].dtype in (dtypes.float16, dtypes.bfloat16)
    # Fast matmul contracts before the narrow product rounds. Exact mode preserves the explicit product cast.
    if op is Ops.ADD and u.dtype == dtypes.float32 and widening(v) and not TPU_EXACT.value: v = v.src[0]
    if op is Ops.ADD and v.op is Ops.MUL and isf(v.dtype) and isf(u.dtype):
      xu, yu = v.src
      if widening(xu) and widening(yu) and xu.src[0].dtype == yu.src[0].dtype: xu, yu = xu.src[0], yu.src[0]
      A, B = s.ev(xu), s.ev(yu)
      if isf(A.d) and isf(B.d) and A.a and B.a and ty(A.d) == ty(B.d) and set(rr) <= set(A.a) & set(B.a):
        con = tuple(sorted(rr, key=lambda r: r.arg[1])); bat = tuple(r for r in A.a if r in B.a and r not in con)  # noqa: E702
        la, lb = tuple(r for r in A.a if r not in B.a), tuple(r for r in B.a if r not in A.a); o = bat + la + lb; pr = TPU_PREC.value  # noqa: E702
        if pr not in ("DEFAULT", "HIGH", "HIGHEST"): raise ValueError(f"invalid TPU_PREC: {pr!r}")
        # v6e DEFAULT loses FP16 mantissa bits. Keep the FP16 rounding, then use a wide dot.
        if A.d == dtypes.float16 and u.dtype == dtypes.float32: A, B = (V(s.lift(t, t.a, dtypes.float32), t.a, dtypes.float32) for t in (A,B))
        if A.d.name != "f32": pr = "DEFAULT"
        d = s.op('dot_general', [A.n, B.n], [s.T(A.a, A.d), s.T(B.a, B.d)], s.T(o, u.dtype),
                 f"dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [{ixs(A.a, bat)}], rhs_batching_dimensions = [{ixs(B.a, bat)}], "
                 f"lhs_contracting_dimensions = [{ixs(A.a, con)}], rhs_contracting_dimensions = [{ixs(B.a, con)}]>, "
                 f"precision_config = [#stablehlo<precision {pr}>, #stablehlo<precision {pr}>]")
        return s.perm(V(d, o, u.dtype), s.ax(V('', o, dtypes.void)))
    if op is Ops.ADD and widening(v) and v.src[0].op is Ops.MUL and TPU_EXACT.value:
      # XLA may fold a narrow multiply followed by a convert into a wide multiply. Round the exact wide product explicitly before accumulation.
      lhs, rhs = map(s.ev, v.src[0].src); axes = s.ax(lhs, rhs); ty32 = s.T(axes, dtypes.float32)  # noqa: E702
      eb, mb = (8,7) if v.src[0].dtype == dtypes.bfloat16 else (5,10)
      wide = s.op("multiply", [s.lift(z, axes, dtypes.float32) for z in (lhs,rhs)], [ty32]*2, ty32)
      x = V(s.op("reduce_precision", [wide], [ty32], ty32, f"exponent_bits = {eb} : i32, mantissa_bits = {mb} : i32"), axes, dtypes.float32)
    else: x = s.ev(u.src[0])
    a = s.ax(x, V('', tuple(rr), dtypes.void)); out = tuple(r for r in a if r not in rr); t, to = s.T((), u.dtype), s.T(out, u.dtype)  # noqa: E702
    bl = u.dtype == dtypes.bool  # bool sum/max is any (or, false), bool prod is all (and, true)
    init = s.const(op is Ops.MUL if bl else identity_element(op, u.dtype), u.dtype).n
    f = ('and' if op is Ops.MUL else 'or') if bl else {Ops.ADD:'add', Ops.MUL:'multiply', Ops.MAX:'maximum'}[op]
    reg = (f'({{\n  ^bb0(%ra: {t}, %rb: {t}):\n    %rs = "stablehlo.{f}"(%ra, %rb) : ({t}, {t}) -> {t}\n'
           f'    "stablehlo.return"(%rs) : ({t}) -> ()\n  }}) ')
    return V(s.op('reduce', [s.lift(x, a, u.dtype), init], [s.T(a, u.dtype), t], to, f"dimensions = array<i64: {ixs(a, rr)}>", reg), out, u.dtype)

def lower(sink:UOp) -> str:
  sink = graph_rewrite(sink, sym, name="stablehlo sym")  # lift validity and fold like codegen does (x*recip(1+x) -> 1-recip(1+x): no inf*0)
  lw = Lower(sink); ends = {e.src[0]: e.src[1:] for e in sink.toposort() if e.op is Ops.END}  # noqa: E702
  sts = [u for u in sink.toposort() if u.op is Ops.STORE]; outs, vals, dims = [], [], {}  # noqa: E702
  for st in sorted(sts, key=lambda st: st.src[0].src[0].arg.slot):
    p = st.src[0].src[0]; rr = tuple(sorted(ends.get(st, ()), key=lambda r: r.arg[1])); n = p.src[0].arg; v = lw.ev(st.src[1])  # noqa: E702
    assert set(v.a) <= set(rr), "STORE value depends on ranges outside its END"
    o = lw.order(st.src[0].src[1], n)
    if o is None: raise NotImplementedError("StableHLO renderer: non-contiguous STORE")
    v = V(lw.lift(v, rr, p.dtype), rr, p.dtype); v = lw.perm(v, tuple(o)); outs.append((p, st))  # noqa: E702
    if o: dims[p.arg.slot] = tuple(r.src[0].arg for r in o); vals.append(v.n)  # stay in the store shape: no relayout copy  # noqa: E702
    else: vals.append(lw.op('reshape', [v.n], [lw.T(v.a, v.d)], f"tensor<{n}x{ty(p.dtype)}>"))
  stored = {p.arg.slot for p, _ in outs}
  ins = sorted({u.src[0] for u in sink.toposort() if u.op is Ops.INDEX and u.src[0].arg.slot not in stored}, key=lambda p: p.arg.slot)
  for p in ins: ds = lw.pd.get(p.arg.slot, {None}); dims[p.arg.slot] = next(iter(ds)) if len(ds) == 1 and None not in ds else (p.src[0].arg,)  # noqa: E702
  allp = sorted({*ins, *[p for p, _ in outs]}, key=lambda p: p.arg.slot)
  def D(p) -> str: return "x".join(map(str, dims.get(p.arg.slot, (p.src[0].arg,))))
  def T(p) -> str: return f"tensor<{D(p)}x{ty(p.dtype)}>"
  hdr = "// " + " ".join(f"{p.arg.slot}:{'o' if p.arg.slot in stored else 'i'}:{ty(p.dtype)}:{p.src[0].arg}:{D(p)}" for p in allp)
  sig, rt = ", ".join(f"%p{p.arg.slot}: {T(p)}" for p in ins), ", ".join(T(p) for p, _ in outs)
  body = re.sub(r"@P(\d+)@", lambda m: T(next(p for p in allp if p.arg.slot == int(m[1]))), "\n".join(lw.L))
  return f"{hdr}\nmodule @m {{\n func.func public @main({sig}) -> ({rt}) {{\n" + body + f"\n  return {', '.join(vals)} : {rt}\n }}\n}}\n"

class StableHLORenderer(Renderer):
  tensor_level = True  # do_to_program hands the pre-codegen SINK straight to lower()
  has_local = False; has_shared = False  # noqa: E702
  def supported_dtypes(self): return {d for d in dtypes.all if d.name in TY}
  def render_sink(self, sink:UOp) -> str: return lower(sink)
