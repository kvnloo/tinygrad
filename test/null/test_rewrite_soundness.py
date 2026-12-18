# Rule-level soundness gate for the live symbolic rewrite rules (tinygrad.uop.symbolic: symbolic_simple < symbolic < sym).
# Nothing is copied: every rule is read from the live PatternMatcher at test time. LHS instances are generated from each rule's own UPat and
# their children are put in normal form for the rule's own ruleset (graph_rewrite only ever fires a rule on such a node), and each instance is
# tried again with its int PARAMs stretched to the dtype edges, where range guards decide. The rule that really fires first (same order as
# PatternMatcher.rewrite) is attributed, and LHS -> RHS is proven with Z3:
#   assume: every PARAM/RANGE in its declared range and the LHS defined (divisor != 0, shift in [0, bits), no signed overflow)
#   prove:  the RHS is defined and overflow free, RHS valid <-> LHS valid (Invalid/gate lanes), equal values on valid lanes
# Fixed width ints keep bitwidth and signedness: unsigned results wrap, signed overflow is UB, weakint is exact, CAST truncates/extends and
# BITCAST reinterprets. A WHERE needs only its chosen arm defined (a C ternary): a RHS that is undefined or overflows only where the LHS skips
# an arm, and is proven once every arm runs (select, as in SSA, LLVM and PTX), is a "speculation", listed and not failed.
# A weak constant is committed to the dtype of the op it meets, as the renderer and the constant folder do. Range analysis (vmin/vmax) reads
# it exactly instead, so when one does not fit, the pair is proven again with exact weak constants: a counterexample under only one of the two
# readings is a "weak-range" finding (see TestKnownRuleBugs), not a rule bug, unless the LHS has no such constant and the committed RHS is
# wrong (the rule made the constant, and what runs decides). UNSAT = sound, SAT = counterexample. KNOWN rules are unsound on master (pinned
# by TestKnownRuleBugs): listed, not failed.
import unittest, random, time, types, linecache
from collections import Counter, defaultdict
from typing import Any, NamedTuple
from tinygrad.uop.ops import UOp, UPat, Ops, PatternMatcher, graph_rewrite, promo_dtype
from tinygrad.dtype import dtypes, DType, Invalid
from tinygrad.uop.symbolic import sym, symbolic, symbolic_simple, no_overflow

try:
  import z3
  from tinygrad.uop.validate import z3_cdiv, z3_floordiv
  HAS_Z3 = True
except ImportError: HAS_Z3 = False

SINTS = (dtypes.int8, dtypes.int16, dtypes.int32, dtypes.int64)
UINTS = (dtypes.uint8, dtypes.uint16, dtypes.uint32, dtypes.uint64)
FIXED = SINTS + UINTS
INTLIKE = FIXED + (dtypes.weakint,)
SUPPORTED = INTLIKE + (dtypes.bool,)
CMP, SHIFTS, BITOPS = (Ops.CMPLT, Ops.CMPNE, Ops.CMPEQ), (Ops.SHL, Ops.SHR), (Ops.AND, Ops.OR, Ops.XOR)
DIVMOD = (Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD)
RING = (Ops.ADD, Ops.MUL) + BITOPS  # these commute with truncation: an unsigned op may meet an out of range weak constant (x-c is x+(-c))
ARITY = {**{o: 2 for o in RING + (Ops.SUB, Ops.MAX) + DIVMOD + CMP + SHIFTS}, Ops.WHERE: 3, Ops.CAST: 1, Ops.BITCAST: 1, Ops.NEG: 1, Ops.TRUNC: 1}
GEN_OPS = set(ARITY) - {Ops.SUB, Ops.NEG}  # the frontend spells x-y as x+y*-1 and -x as x*-1, so they are only encoded, never generated
LEAF_OPS = (Ops.ADD, Ops.MUL, Ops.DIV, Ops.MOD, Ops.MAX, Ops.AND, Ops.SHR, Ops.WHERE, Ops.CAST)
CLASSES = ("integer", "boolean", "dtype-cast", "pad/invalid", "where", "div", "mod", "shift", "bitcast")
INTERESTING = (0, 1, -1, 2, -2, 3, 5, 7, 8, 15, 16, 31, 64, 100, -100, 127, -128, 128, 255, 256, 1000, -1000, 32767, -32768, 65535,
               2**31-1, -2**31, 2**32-1, 2**63-1, -2**63)
SEED, ATTEMPTS, BUDGET_S = 1337, 6, 15.0  # instances tried per rule (each also at up to 3 dtype edges), and the cpu budget of the sweep
# per query caps: z3's resource count (deterministic) stops a query at 1M, a solved one takes ~300 (median). The count is no time bound: a
# few shapes (Int <-> bit-vector bridges) count slowly, one took 23s to reach 1M, so a wall clock timeout cuts those. Any query z3 gives up
# on, the follow-ups that classify a result included (wrap reading, exact reading, both WHERE arms, vacuity), makes the instance unknown:
# neither proven nor failed, so a loaded machine can only prove less, never fail the gate
RLIMIT, TIMEOUT_MS = 1_000_000, 500
BINSYM = {Ops.ADD: "+", Ops.SUB: "-", Ops.MUL: "*", Ops.DIV: "//", Ops.MOD: "%", Ops.TRUNCDIV: "/t", Ops.TRUNCMOD: "%t", Ops.AND: "&",
          Ops.OR: "|", Ops.XOR: "^", Ops.SHL: "<<", Ops.SHR: ">>", Ops.CMPLT: "<", Ops.CMPNE: "!=", Ops.CMPEQ: "=="}
LISTED = ("weak-range", "speculation")  # counterexample kinds that are listed, not failed
# rules unsound on master, each pinned by a test in TestKnownRuleBugs: a counterexample of the pinned kind is listed (key: the rule's source)
KNOWN = {'(UPat.var("x", dtypes.weakint) + UPat.cvar("c")).cast(dtypes.sints, name="cast")': "overflow",  # test_cast_add_keeps_no_overflow
         '(UPat.var("y", dtypes.wints)+UPat.var("c").where(UPat.var("t"), UPat.var("f")))': "overflow",  # test_where_add_keeps_no_overflow
         "UPat({Ops.CMPLT, Ops.CMPEQ, Ops.DIV, Ops.MOD, Ops.PARAM, Ops.EXTERN, Ops.SPECIAL}": "validity",  # test_invalid_compare_stays_invalid
         '(UPat.var("x") < UPat.var("x"), ': "validity", 'dtypes.weakint)).eq(UPat.var("x"))': "validity"}  # x<x, x==x: the same test

def bits(dt:DType) -> int: return 8*dt.itemsize if dt in FIXED else 64
def wrap_py(v:int, dt:DType) -> int: return (v - int(dt.min)) % 2**bits(dt) + int(dt.min) if dt in FIXED else v
def op_dtypes(o:Ops) -> tuple[DType, ...]:
  if o in CMP: return (dtypes.bool,)
  if o in (Ops.ADD, Ops.MUL, Ops.MAX, Ops.WHERE, Ops.CAST) + BITOPS: return SUPPORTED
  return FIXED if o is Ops.BITCAST else INTLIKE

def dname(dt:DType) -> str: return str(dt).removeprefix("dtypes.")
def nodes(u:UOp) -> set[UOp]:
  seen:set[UOp] = set()
  stack = [u]
  while stack:
    if (x:=stack.pop()) not in seen:
      seen.add(x)
      stack.extend(x.src)
  return seen
def leaves(u:UOp) -> list[UOp]: return sorted((x for x in nodes(u) if x.op in (Ops.PARAM, Ops.RANGE)), key=render)
def render(u:UOp) -> str:
  if u.op is Ops.PARAM: return u.arg.name
  if u.op is Ops.RANGE: return "r" + "".join(str(a) for a in (u.arg if isinstance(u.arg, tuple) else (u.arg,)) if isinstance(a, int))
  if u.op is Ops.CONST: return "Invalid" if u.arg is Invalid else repr(u.arg)
  if u.op is Ops.CAST: return f"{dname(u.dtype)}({render(u.src[0])})"
  if u.op is Ops.BITCAST: return f"bitcast<{dname(u.dtype)}>({render(u.src[0])})"
  if u.op is Ops.WHERE: return "({} ? {} : {})".format(*map(render, u.src))
  if u.op in BINSYM and len(u.src) == 2: return f"({render(u.src[0])}{BINSYM[u.op]}{render(u.src[1])})"
  return f"{u.op.name.lower()}({', '.join(map(render, u.src))})"
def decl(u:UOp) -> str: return ", ".join(f"{render(x)}:{dname(x.dtype)} in [{x.vmin}, {x.vmax}]" for x in leaves(u))

# *** Z3 semantics ***

class Unsupported(Exception): pass

class Term(NamedTuple):
  val: Any  # z3 Int for ints, z3 Bool for bool
  ok: Any   # the lane is valid (not Invalid)
  df: Any   # defined: no x/0, x%0, MIN/-1 or out of range shift on a valid lane
  nf: Any   # no signed overflow on a valid lane

def is_lit(v:Any) -> bool: return z3.is_int_value(v) or z3.is_true(v) or z3.is_false(v)
def width(x:UOp) -> int:  # bits that hold every value of x: weakint values stay inside vmin/vmax
  return bits(x.dtype) if x.dtype in FIXED else max(64, 1 + max(abs(int(x.vmin)).bit_length(), abs(int(x.vmax)).bit_length()))
def fits_in(s:DType, d:DType) -> bool: return s == dtypes.bool or (s in FIXED and d.min <= s.min and s.max <= d.max)
def z3_wrap(v:Any, d:DType) -> Any:
  return z3.IntVal(wrap_py(v.as_long(), d), v.ctx) if z3.is_int_value(v) else (v - int(d.min)) % (2**bits(d)) + int(d.min)
def conv(v:Any, s:DType, d:DType) -> Any:
  if s == d: return v
  if d == dtypes.bool: return v != 0
  if s == dtypes.bool: v = z3.If(v, z3.IntVal(1, v.ctx), z3.IntVal(0, v.ctx))
  return v if d == dtypes.weakint or fits_in(s, d) else z3_wrap(v, d)

class Enc:
  """UOp -> Term. exact=False commits a weak operand to the dtype of the op it meets (what runs), exact=True reads it like vmin/vmax do.
  eager=False needs only the chosen arm of a WHERE defined (a C ternary), eager=True needs both (select)"""
  def __init__(self, ctx:Any, memo:dict[UOp, Term], dom:list, exact:bool=False, wrap_signed:bool=False, bvs:dict|None=None, eager:bool=False):
    self.ctx, self.memo, self.dom, self.exact, self.wrap_signed, self.eager, self.oor = ctx, memo, dom, exact, wrap_signed, eager, False
    self.bvs:dict[UOp, tuple[Any, bool]] = {} if bvs is None else bvs  # bit-vector (and signedness) behind a bitop result
    self.T, self.F = z3.BoolVal(True, ctx), z3.BoolVal(False, ctx)
  def __call__(self, u:UOp) -> Term:
    if (t:=self.memo.get(u)) is None:
      t = self.enc(u)
      if u.src and all(s in self.memo and is_lit(self.memo[s].val) for s in u.src): t = Term(*[z3.simplify(e) for e in t])  # constant subtree
      self.memo[u] = t
    return t
  def arg(self, x:UOp, v:Any, d:DType, ring:bool=False) -> Any:
    # unsigned ring ops commute with truncation, so only the other ops can tell an exact weak constant from a committed one
    if x.dtype == dtypes.weakint and d in FIXED and not d.min <= x.vmin <= x.vmax <= d.max and not (ring and d in UINTS):
      self.oor = True
      if self.exact: return v
    return conv(v, x.dtype, d)
  def fin(self, exact:Any, dt:DType, df:Any) -> tuple[Any, Any, Any]:
    if dt in UINTS: return z3_wrap(exact, dt), df, self.T
    if dt in SINTS: return (z3_wrap(exact, dt) if self.wrap_signed else exact), df, z3.And(exact >= int(dt.min), exact <= int(dt.max))
    return exact, df, self.T
  def enc(self, u:UOp) -> Term:
    T, F, dt = self.T, self.F, u.dtype
    if u.is_invalid: return Term(z3.FreshBool("inv", self.ctx), F, T, T)
    if dt not in SUPPORTED: raise Unsupported(f"{u.op} of {dt}")
    if u.op is Ops.CONST:
      if dt == dtypes.bool: return Term(z3.BoolVal(bool(u.arg), self.ctx), T, T, T)
      if isinstance(u.arg, int): return Term(z3.IntVal(u.arg, self.ctx), T, T, T)
      raise Unsupported(f"const {u.arg!r}")
    if u.op is Ops.PARAM:
      if dt == dtypes.bool:
        v = z3.FreshBool(u.arg.name, self.ctx)
        if u.vmin == u.vmax: self.dom.append(v == bool(u.vmin))
      else:
        v = z3.FreshInt(u.arg.name, self.ctx)
        self.dom.extend([v >= int(u.vmin), v <= int(u.vmax)])
      return Term(v, T, T, T)
    if u.op is Ops.RANGE:
      if len(u.src) != 1 or u.src[0].op is not Ops.CONST: raise Unsupported("RANGE end")
      v = z3.FreshInt("r", self.ctx)
      self.dom.extend([v >= 0, v < u.src[0].arg])
      return Term(v, T, T, T)
    if u.op in (Ops.CAST, Ops.BITCAST):
      s, sdt = self(u.src[0]), u.src[0].dtype
      if u.src[0].is_invalid: return Term(s.val if dt == dtypes.bool else z3.FreshInt("inv", self.ctx), F, T, T)
      if u.op is Ops.CAST: return Term(conv(s.val, sdt, dt), s.ok, s.df, s.nf)
      if not (sdt in FIXED and dt in FIXED and sdt.itemsize == dt.itemsize): raise Unsupported(f"bitcast {sdt} -> {dt}")
      return Term(s.val if sdt == dt else z3_wrap(s.val, dt), s.ok, s.df, s.nf)
    if u.op is Ops.WHERE:
      if u.src[0].dtype != dtypes.bool: raise Unsupported("WHERE cond")
      c, t, f = [self(x) for x in u.src]
      def arms(a:Any, b:Any) -> Any: return z3.And(a, b) if self.eager else z3.If(c.val, a, b)
      return Term(z3.If(c.val, self.arg(u.src[1], t.val, dt), self.arg(u.src[2], f.val, dt)), z3.And(c.ok, z3.If(c.val, t.ok, f.ok)),
                  z3.And(c.df, z3.Or(z3.Not(c.ok), arms(t.df, f.df))), z3.And(c.nf, z3.Or(z3.Not(c.ok), arms(t.nf, f.nf))))
    if u.op in ARITY and len(u.src) == ARITY[u.op]:
      srcs = [self(x) for x in u.src]
      val, odf, onf = self.alu(u, srcs)
      ok = z3.And(*[s.ok for s in srcs]) if len(srcs) > 1 else srcs[0].ok
      return Term(val, ok, z3.And(*[s.df for s in srcs], z3.Or(z3.Not(ok), odf)), z3.And(*[s.nf for s in srcs], z3.Or(z3.Not(ok), onf)))
    raise Unsupported(f"op {u.op}")
  def alu(self, u:UOp, srcs:list[Term]) -> tuple[Any, Any, Any]:
    T, op, dt = self.T, u.op, u.dtype
    if op in CMP:
      if (odt:=promo_dtype(u.src)) not in SUPPORTED: raise Unsupported(f"compare {odt}")
      a, b = [self.arg(x, s.val, odt) for s, x in zip(srcs, u.src)]
      if odt == dtypes.bool and op is Ops.CMPLT: return z3.And(z3.Not(a), b), T, T
      return (a < b if op is Ops.CMPLT else a != b if op is Ops.CMPNE else a == b), T, T
    if op in SHIFTS:
      if dt not in INTLIKE or u.src[1].dtype not in INTLIKE: raise Unsupported(f"shift {dt}")
      a, b, n = self.arg(u.src[0], srcs[0].val, dt), srcs[1].val, bits(dt)
      lo, hi = (b.as_long(), b.as_long()) if z3.is_int_value(b) else (max(0, int(u.src[1].vmin)), min(n-1, int(u.src[1].vmax)))
      def shifted(k:int) -> Any: return a * 2**k if op is Ops.SHL else a / 2**k
      ks = [k for k in range(lo, hi+1) if 0 <= k < n] or [0]
      r = shifted(ks[-1])
      for k in reversed(ks[:-1]): r = z3.If(b == k, shifted(k), r)  # a case split per amount keeps every branch linear
      return self.fin(r, dt, z3.And(b >= 0, b < n))
    args = [self.arg(x, s.val, dt, ring=op in RING) for s, x in zip(srcs, u.src)]
    if dt == dtypes.bool:  # python_alu on bools, truncated back to bool
      if op in (Ops.ADD, Ops.OR, Ops.MAX): return z3.Or(*args), T, T
      if op in (Ops.MUL, Ops.AND): return z3.And(*args), T, T
      if op in (Ops.XOR, Ops.SUB): return z3.Xor(*args), T, T
      if op in (Ops.NEG, Ops.TRUNC): return args[0], T, T
      raise Unsupported(f"bool {op}")
    if op is Ops.NEG: return self.fin(-args[0], dt, T)
    if op is Ops.TRUNC: return args[0], T, T
    a, b = args
    if op is Ops.ADD: return self.fin(a + b, dt, T)
    if op is Ops.SUB: return self.fin(a - b, dt, T)
    if op is Ops.MUL: return self.fin(a * b, dt, T)
    if op is Ops.MAX: return z3.If(a < b, b, a), T, T
    if op in DIVMOD:
      q = z3_floordiv(a, b) if op in (Ops.DIV, Ops.MOD) else z3_cdiv(a, b)
      r = q if op in (Ops.DIV, Ops.TRUNCDIV) else a - b*q
      if dt in SINTS: return self.fin(r, dt, z3.And(b != 0, z3.Not(z3.And(a == int(dt.min), b == -1))))
      return r, b != 0, T  # unsigned: in range when the operands are, so never wrapped (an exact weak operand stays exact, like vmin/vmax)
    if op in BITOPS: return self.bitop(u, args), T, T
    raise Unsupported(f"op {op}")
  def bitop(self, u:UOp, args:list) -> Any:
    op, dt, sgn = u.op, u.dtype, u.dtype not in UINTS
    n = bits(dt) if dt in FIXED else max(width(x) for x in u.src)
    A, B = [self.bv(x, n, v) for x, v in zip(u.src, args)]  # only the n-bit patterns of the operands matter
    self.bvs[u] = (R:=A & B if op is Ops.AND else A | B if op is Ops.OR else A ^ B, sgn)
    a, b = args
    if z3.is_int_value(a): a, b = b, a
    if z3.is_int_value(b):  # the fast paths of tinygrad.uop.validate, on the n-bit pattern of the constant
      c, ones = (b.as_long() + 2**(n-1)) % 2**n - 2**(n-1), 2**n-1 if dt in UINTS else -1
      if c == 0: return z3.IntVal(0, self.ctx) if op is Ops.AND else a
      if c == -1: return a if op is Ops.AND else z3.IntVal(ones, self.ctx) if op is Ops.OR else ones - a
      if op is Ops.AND and c > 0 and c & (c+1) == 0: return a % (c+1)
      if op is Ops.AND and c < 0 and -c & (-c-1) == 0: return a - a % -c
    return z3.BV2Int(R, is_signed=sgn)
  # bit-vector views: z3 solves Int2BV(BV2Int(..)) chains slowly, so an operand of a bitop is read from the bit-vector it was built from
  def bv(self, x:UOp, n:int, v:Any=None) -> Any:
    """the low n bits of x (or of v, its value as an operand); an Invalid lane reads as 0, every use of it is masked by ok"""
    if x.is_invalid: return z3.BitVecVal(0, n, self.ctx)
    if z3.is_int_value(v:=self(x).val if v is None else v): return z3.BitVecVal(v.as_long() % 2**n, n, self.ctx)
    X, xs = vw if (vw:=self.view(x)) is not None else (z3.Int2BV(v, width(x)), x.dtype not in UINTS)
    return X if X.size() == n else z3.Extract(n-1, 0, X) if X.size() > n else (z3.SignExt if xs else z3.ZeroExt)(n - X.size(), X)
  def view(self, x:UOp) -> tuple[Any, bool]|None:
    """the bit-vector (and signedness) x is built from: a bitop, and (not exact: values are in range) a constant shift, an int cast or a gate"""
    if (vw:=self.bvs.get(x)) is not None or self.exact or x.dtype not in FIXED: return vw
    n, s = bits(x.dtype), x.dtype in SINTS
    if x.op in SHIFTS and x.src[0].dtype == x.dtype and z3.is_int_value(k:=self(x.src[1]).val) and 0 <= (k:=k.as_long()) < n:
      A = self.bv(x.src[0], n)
      vw = (A << k if x.op is Ops.SHL else A >> k if s else z3.LShR(A, k)), s
    elif x.op in (Ops.CAST, Ops.BITCAST) and x.src[0].dtype in INTLIKE and not x.src[0].is_invalid: vw = self.bv(x.src[0], n), s
    elif x.op is Ops.WHERE: vw = z3.If(self(x.src[0]).val, self.bv(x.src[1], n), self.bv(x.src[2], n)), s
    if vw is not None: self.bvs[x] = vw
    return vw
  def native(self, x:UOp) -> str|None:
    """how x reads as a bit-vector with no Int2BV of an arithmetic term: "bv" (a bitop under shifts, casts and gates), "leaf" or None"""
    if x.op in BITOPS and x in self.bvs: return "bv"
    if x.is_invalid or x.op in (Ops.PARAM, Ops.RANGE) or z3.is_int_value(self(x).val): return "leaf"
    if self.view(x) is None: return None
    ns = {self.native(s) for s in (x.src[1:] if x.op is Ops.WHERE else x.src[:1])}
    return None if None in ns else "bv" if "bv" in ns else "leaf"

class Verdict(NamedTuple):
  status: str                # unsat | sat | unknown | vacuous (the LHS is never defined)
  kind: str = ""             # sat only: value | validity | undefined | overflow (the RHS adds signed overflow, same bits) | weak-range
                             # | speculation (undefined or overflow only on a WHERE arm the LHS skips)
  cex: dict|None = None      # printable counterexample
  assign: dict|None = None   # leaf UOp -> python value

def _pyval(v:Any) -> Any: return True if z3.is_true(v) else False if z3.is_false(v) else v.as_long() if z3.is_int_value(v) else str(v)
def _goal(enc:Enc, L:Term, R:Term, lhs:UOp, rhs:UOp) -> list:
  # two values differ iff their bits do (wide enough for both): compare bit-vectors when both sides are built from them, so z3 needs no
  # bridge from Int (a signed overflow of the RHS is a counterexample of its own, the LHS has none, and committed weak constants keep every
  # fixed width value in range)
  if not enc.exact and lhs.dtype == rhs.dtype and lhs.dtype in INTLIKE and None not in (ns:={enc.native(lhs), enc.native(rhs)}) and "bv" in ns:
    n = max(width(lhs), width(rhs), *(vw[0].size() for x in (lhs, rhs) if (vw:=enc.view(x)) is not None))
    differ = enc.bv(lhs, n) != enc.bv(rhs, n)
  else: differ = L.val != conv(R.val, rhs.dtype, lhs.dtype)
  return [z3.Not(R.df), L.ok != R.ok, z3.And(L.ok, differ)]
def witness(lhs:UOp, memo:dict[UOp, Term], f:Any) -> bool:
  """f (every leaf in range, the LHS defined) holds at a sample point: then a proof is not vacuous, with no solver call"""
  xs, rng = leaves(lhs), random.Random(len(memo))
  for pick in range(4):
    pt = [int(x.vmin) if pick == 0 else int(x.vmax) if pick == 1 else rng.randint(int(x.vmin), int(x.vmax)) for x in xs]
    subs = [(memo[x].val, z3.BoolVal(bool(v), f.ctx) if x.dtype == dtypes.bool else z3.IntVal(v, f.ctx)) for x, v in zip(xs, pt)]
    if z3.is_true(z3.simplify(z3.substitute(f, *subs) if subs else f)): return True
  return False
def _solver(ctx:Any) -> Any:
  s = z3.Solver(ctx=ctx)
  s.set("rlimit", RLIMIT)
  s.set("timeout", TIMEOUT_MS)
  return s

def solve(ctx:Any, lhs:UOp, rhs:UOp, exact:bool=False, eager:bool=False) -> tuple[Verdict, str]:
  """the verdict for one reading of weak constants, and which side first meets a weak constant out of range for its op ("lhs", "rhs" or "")"""
  memo:dict[UOp, Term] = {}
  dom:list = []
  enc = Enc(ctx, memo, dom, exact, eager=eager)
  L = enc(lhs)
  side = "lhs" if enc.oor else ""
  R = enc(rhs)
  side = side or ("rhs" if enc.oor else "")
  # one fresh solver per query: adding to a solver after a check switches z3 to its (much slower) incremental core
  s = _solver(ctx)
  s.add(*dom, L.df, L.nf, z3.Or(*_goal(enc, L, R, lhs, rhs), z3.Not(R.nf)))
  if (r:=s.check()) == z3.unsat:  # proven, unless the LHS is never defined at all
    if witness(lhs, memo, z3.And(*dom, L.df, L.nf)): return Verdict("unsat"), side
    (pre:=_solver(ctx)).add(*dom, L.df, L.nf)
    return Verdict("unsat" if (p:=pre.check()) == z3.sat else "vacuous" if p == z3.unsat else "unknown"), side
  if r != z3.sat: return Verdict("unknown"), side
  m, kind = s.model(), "overflow"
  # classify: re-encode the RHS with two's complement wrap on signed ops (what the hardware computes); a remaining difference is a wrong value
  lset, dom2 = nodes(lhs), list(dom)
  enc2 = Enc(ctx, {k:v for k,v in memo.items() if k in lset}, dom2, exact, True, {k:v for k,v in enc.bvs.items() if k in lset}, eager)
  R2 = enc2(rhs)
  s2 = _solver(ctx)
  s2.add(*dom2, L.df, L.nf, z3.Or(*_goal(enc2, L, R2, lhs, rhs)))
  if (r2:=s2.check()) == z3.sat:
    m, R = s2.model(), R2
    kind = "undefined" if z3.is_true(m.eval(z3.Not(R.df), True)) else "validity" if z3.is_true(m.eval(L.ok != R.ok, True)) else "value"
  elif r2 != z3.unsat: return Verdict("unknown"), side  # z3 gave up on the wrap reading: the kind, so KNOWN or LISTED, is undecided
  def ev(e:Any) -> Any: return _pyval(m.eval(e, model_completion=True))
  assign = {x: ev(memo[x].val) for x in leaves(lhs)}
  cex = {"lhs": render(lhs), "rhs": render(rhs), "dtype": dname(lhs.dtype), "leaves": decl(lhs), "inputs": {render(k):v for k,v in assign.items()},
         "lhs_val": ev(L.val) if ev(L.ok) else "Invalid", "rhs_val": ev(conv(R.val, rhs.dtype, lhs.dtype)) if ev(R.ok) else "Invalid",
         "rhs_defined": ev(R.df), "rhs_no_signed_overflow": ev(R.nf), "weak": "exact" if exact else "committed"}
  return Verdict("sat", kind, cex, assign), side

def readings(ctx:Any, lhs:UOp, rhs:UOp) -> Verdict:
  """prove LHS == RHS with weak constants committed; if one is out of range for its op, also read exactly (vmin/vmax) and compare"""
  w, side = solve(ctx, lhs, rhs)
  # a LHS that means the same under both readings and a RHS that is wrong as it runs: the rule made the constant, not range analysis
  if not side or (side == "rhs" and w.status == "sat"): return w
  e, _ = solve(ctx, lhs, rhs, exact=True)
  if w.status == e.status == "sat": return w
  if "unknown" in (w.status, e.status): return Verdict("unknown")
  if "sat" in (w.status, e.status): return (w if w.status == "sat" else e)._replace(kind="weak-range")
  return Verdict("unsat" if "unsat" in (w.status, e.status) else "vacuous")

def check(lhs:UOp, rhs:UOp, ctx:Any=None) -> Verdict:
  if ctx is None: ctx = z3.Context()
  v = readings(ctx, lhs, rhs)
  # undefined or overflow only where a WHERE of the LHS skips an arm, and proven once both arms run: the rule speculates that arm
  if v.status == "sat" and v.kind in ("undefined", "overflow") and any(x.op is Ops.WHERE for x in nodes(lhs)):
    if (e:=solve(ctx, lhs, rhs, eager=True)[0].status) in ("unsat", "vacuous"): return v._replace(kind="speculation")
    if e == "unknown": return Verdict("unknown")
  return v

def concrete(u:UOp, assign:dict[UOp, Any]) -> Any:
  """evaluate u at a point with tinygrad's own constant folder (exec_alu): substitute the leaves and rewrite with sym"""
  r = graph_rewrite(u.substitute({k:UOp.const(v, k.dtype) for k,v in assign.items()}), sym)
  if r.op is Ops.CAST and r.src[0].op is Ops.CONST and isinstance(r.src[0].arg, int): return wrap_py(r.src[0].arg, r.dtype)
  return r.arg if r.op is Ops.CONST else render(r)

# *** UPat driven generator ***

def is_const_pat(p:UPat) -> bool: return p.op is not None and set(p.op) <= {Ops.CONST}

class Gen:
  """builds a random UOp matching a UPat: leaves are PARAMs with random ranges, weak constants, RANGEs, gated values and small expressions"""
  def __init__(self, rng:random.Random):
    self.rng, self.n = rng, 0
    self.env:dict[str, UOp] = {}
  def var(self, dt:DType) -> UOp:
    self.n += 1
    if dt == dtypes.bool: return UOp.variable(f"b{self.n}", False, True, dtypes.bool)
    lo, hi = (int(dt.min), int(dt.max)) if dt in FIXED else (-2**20, 2**20)
    if (r:=self.rng.random()) < 0.3 and dt.itemsize <= 2: a, b = lo, hi
    elif r < 0.55: a, b = 0, self.rng.choice((1, 2, 3, 7, 15, 100, 255, 1000))
    elif r < 0.75 and lo < 0: a = -(b:=self.rng.choice((1, 3, 10, 100, 1000)))
    else:
      a = self.rng.choice([v for v in INTERESTING if lo <= v <= hi])
      b = a + self.rng.choice((1, 2, 5, 20, 300))
    a = max(lo, min(a, hi - 1))
    return UOp.variable(f"a{self.n}", a, min(hi, max(b, a + 1)), dt)
  def cval(self, dt:DType, ctx:DType|None, wide:bool=False) -> int:
    """a weak constant in range for the op it meets, or (wide) negative for an unsigned ring op"""
    rdt = ctx if ctx is not None and ctx in FIXED else dt if dt in FIXED else None
    lo, hi = (int(rdt.min), int(rdt.max)) if rdt is not None else (-2**20, 2**20)
    if wide and rdt in UINTS: lo = -min(hi, 2**20)
    if self.rng.random() < 0.75: return self.rng.choice([v for v in INTERESTING if lo <= v <= hi])
    return self.rng.randint(max(lo, -300), min(hi, 300))
  def leaf(self, dts:tuple[DType, ...], ctx:DType|None, depth:int, inv:bool, shift:DType|None, wide:bool) -> UOp|None:
    dt, r = self.rng.choice(dts), self.rng.random()
    if inv and r < 0.1: return UOp.invalid()
    if shift is not None:  # shift amount: a small constant or a small ranged variable
      if r < 0.7 or dt not in INTLIKE: return UOp.const(self.rng.choice((0, 1, 2, 3, bits(shift)-1, self.rng.randint(0, bits(shift)-1))))
      self.n += 1
      return UOp.variable(f"s{self.n}", 0, min(bits(shift)-1, 7), dt)
    if dt == dtypes.weakint and ctx is not None: return UOp.const(self.cval(dt, ctx, wide))  # a weak operand of a fixed width op
    if dt == dtypes.bool:
      if r < 0.5 or depth >= 2: return self.var(dt)
      if r < 0.6: return UOp.const(self.rng.random() < 0.5, dtypes.bool)
      return self.gen(UPat(self.rng.choice(CMP)), (dtypes.bool,), None, depth+1)
    if r < 0.45 or depth >= 2: return self.var(dt)
    if r < 0.6: return UOp.const(self.cval(dt, ctx), dt)
    if r < 0.7 and dt == dtypes.weakint:
      self.n += 1
      return UOp.range(UOp.const(self.rng.randint(1, 16)), self.n)
    if r < 0.77: return self.var(dtypes.bool).where(self.var(dt), UOp.invalid())  # gated (pad/valid) value
    return self.gen(UPat(self.rng.choice(LEAF_OPS)), (dt,), ctx, depth+1)
  def const(self, p:UPat, dts:tuple[DType, ...], ctx:DType|None, shift:DType|None, wide:bool) -> UOp|None:
    if p.arg is Invalid: return UOp.invalid()
    if isinstance(p.arg, bool): return UOp.const(p.arg, dtypes.bool) if dtypes.bool in dts else None
    if isinstance(p.arg, int):  # a constant the pattern asks for: kept in range for the op unless it wraps anyway
      return UOp.const(p.arg) if dtypes.weakint in dts and (ctx is None or ctx not in FIXED or wide or ctx.min <= p.arg <= ctx.max) else None
    if p.arg is not None or not (cands:=[d for d in dts if d in (dtypes.weakint, dtypes.bool)]): return None
    if self.rng.choice(cands) == dtypes.bool: return UOp.const(self.rng.random() < 0.5, dtypes.bool)
    return UOp.const(self.rng.randint(0, bits(shift)-1) if shift is not None else self.cval(dtypes.weakint, ctx, wide))
  def operands(self, cps:list[UPat], dt:DType, depth:int, inv:bool=False, wide:bool=False) -> list[UOp|None]:
    if dt not in FIXED: return [self.gen(c, (dt,), None, depth, inv) for c in cps]
    if not (strong:=[i for i,c in enumerate(cps) if not is_const_pat(c)]): return [None]
    k = self.rng.choice(strong)  # one operand carries the fixed dtype, the other may be a weak constant
    return [self.gen(c, (dt,) if i == k else (dt, dtypes.weakint), dt, depth, inv and i != k, wide=wide) for i,c in enumerate(cps)]
  def build(self, p:UPat, dts:tuple[DType, ...], ctx:DType|None, depth:int, shift:DType|None, wide:bool) -> UOp|None:
    assert p.op is not None
    if not (ops:=sorted((o for o in p.op if o in GEN_OPS or o is Ops.CONST), key=lambda o: o.name)): return None
    if (o:=self.rng.choice(ops)) is Ops.CONST: return self.const(p, dts, ctx, shift, wide)
    if p.src is None: cps = [UPat()] * ARITY[o]
    else: cps = list(s) if isinstance(s:=self.rng.choice(p.src), tuple) else [next(iter(s))] * ARITY[o]
    if len(cps) != ARITY[o]: return None
    cast_arg = p.arg if o in (Ops.CAST, Ops.BITCAST) and isinstance(p.arg, DType) else None
    # an expression under a fixed width op is never weakint: only weak constants meet fixed width values
    odts = [d for d in dts if d in op_dtypes(o) and (cast_arg is None or d == cast_arg) and not (ctx in FIXED and d == dtypes.weakint)]
    if not odts: return None
    dt = self.rng.choice(odts)
    kids: list[UOp|None]
    if o is Ops.CAST: kids = [self.gen(cps[0], tuple(d for d in SUPPORTED if d != dt), None, depth)]
    elif o is Ops.BITCAST: kids = [self.gen(cps[0], tuple(d for d in FIXED if d.itemsize == dt.itemsize and d != dt), None, depth)]
    elif o in (Ops.NEG, Ops.TRUNC): kids = [self.gen(cps[0], (dt,), ctx, depth)]
    elif o in SHIFTS:
      kids = [self.gen(cps[0], (dt,), dt if dt in FIXED else None, depth)]
      kids.append(self.gen(cps[1], (dt, dtypes.weakint) if dt in FIXED else (dtypes.weakint,), None, depth, shift=dt))
    elif o is Ops.WHERE: kids = [self.gen(cps[0], (dtypes.bool,), None, depth)] + self.operands(cps[1:], dt, depth, True)
    elif o in CMP: kids = self.operands(cps, self.rng.choice(SUPPORTED), depth)
    else: kids = self.operands(cps, dt, depth, wide=o in RING and dt in UINTS)
    if any(k is None for k in kids): return None
    if o in DIVMOD and (d:=kids[1]) is not None and not d.is_invalid and d.vmin == d.vmax == 0: return None  # always x/0: never defined
    # a shift amount that can be negative: that lane is undefined, and the constant folder raises on it (test_shift_by_negative_amount_folds)
    if o in SHIFTS and (a:=kids[1]) is not None and not a.is_invalid and a.vmin < 0: return None
    try: u = UOp(o, src=tuple(k for k in kids if k is not None), arg=dt if o in (Ops.CAST, Ops.BITCAST) else None)
    except Exception: return None  # SPEC=2 rejects ill typed nodes at construction
    return u if u.dtype in dts else None
  def gen(self, p:UPat, want:tuple[DType, ...], ctx:DType|None=None, depth:int=0, inv:bool=False, shift:DType|None=None,
          wide:bool=False) -> UOp|None:
    if p.is_any:
      alts = list(p.src[0])
      self.rng.shuffle(alts)
      return next((u for a in alts if (u:=self.gen(a, want, ctx, depth, inv, shift, wide)) is not None), None)
    if p.name is not None and p.name in self.env: u = self.env[p.name]
    elif is_const_pat(p) and p.arg is Invalid: u = UOp.invalid()
    else:
      if not (dts:=tuple(d for d in want if p.match_dtype is None or d in p.match_dtype)): return None
      if p.op is None: u = None if p.src is not None else self.leaf(dts, ctx, depth, inv, shift, wide)
      else: u = self.build(p, dts, ctx, depth, shift, wide)
    if u is None or (u.dtype not in want and not u.is_invalid): return None
    if p.name is not None: self.env[p.name] = u
    return u

# *** sweep over the live rules ***

RULESETS = (("symbolic_simple", symbolic_simple), ("symbolic", symbolic), ("sym", sym))

def fire(pm:PatternMatcher, u:UOp) -> tuple[UPat, UOp]|None:
  """PatternMatcher.rewrite, but also returns the UPat of the rule that fired"""
  ler = {s.op for s in u.src}
  for p, match, early_reject in pm.pdict.get(u.op, []):
    if not early_reject.issubset(ler): continue
    if (ret:=match(u, None)) is not None and ret is not u: return p, ret
  return None

def reachable(raw:UOp, pm:PatternMatcher) -> tuple[UOp|None, str]:
  """the node graph_rewrite(pm) would see: the children of raw in normal form for pm"""
  try: kids = tuple(graph_rewrite(s, pm) for s in raw.src)
  except Exception: return None, "norm-error"
  if any(k.dtype != s.dtype and not k.is_invalid for k, s in zip(kids, raw.src)): return None, "norm-dtype"
  if (lhs:=raw.replace(src=kids) if kids != raw.src else raw).dtype != raw.dtype: return None, "norm-dtype"
  if lhs.op in DIVMOD and not lhs.src[1].is_invalid and lhs.src[1].vmin == lhs.src[1].vmax == 0: return None, "div-by-0"
  return lhs, ""

def widen(u:UOp, how:str) -> UOp:
  """u with every int PARAM stretched to the edge of its dtype ("both" edges, or only the "low" or the "high" one): a guard that reads
  vmin/vmax is then tried where it decides, at the dtype edges (and a rule that drops one is caught there)"""
  def edge(x:UOp) -> UOp:
    lo, hi = (int(x.dtype.min), int(x.dtype.max)) if x.dtype in FIXED else (-2**20, 2**20)
    return UOp.variable(x.arg.name, int(x.vmin) if how == "high" else lo, int(x.vmax) if how == "low" else hi, x.dtype)
  return u.substitute({x: edge(x) for x in nodes(u) if x.op is Ops.PARAM and x.dtype in INTLIKE})

def pat_ops(p:UPat, acc:set) -> set:
  if p.op is not None: acc.update(p.op)
  if is_const_pat(p) and p.arg is Invalid: acc.add("Invalid")
  for s in p.src or []:
    for c in (s if isinstance(s, tuple) else (next(iter(s)),)): pat_ops(c, acc)
  return acc

def classes(rule_ops:set, lhs:UOp) -> set[str]:
  c = {"boolean"} if lhs.dtype == dtypes.bool else {"integer"} if lhs.dtype in INTLIKE else set()
  if "Invalid" in rule_ops or any(x.is_invalid for x in nodes(lhs)): c.add("pad/invalid")
  for name, ops in (("where", {Ops.WHERE}), ("div", {Ops.DIV, Ops.TRUNCDIV}), ("mod", {Ops.MOD, Ops.TRUNCMOD}), ("shift", set(SHIFTS)),
                    ("bitcast", {Ops.BITCAST}), ("dtype-cast", {Ops.CAST})):
    if rule_ops & ops: c.add(name)
  return c

def rule_name(i:int) -> str:
  p = sym.patterns[i][0]
  return f"sym[{i}] {p.location[0].rsplit('/', 1)[-1]}:{p.location[1]}" if getattr(p, "location", None) else f"sym[{i}]"
def known(i:int, kind:str) -> bool:
  loc = getattr(sym.patterns[i][0], "location", None)
  return loc is not None and any(k in linecache.getline(*loc) and v == kind for k, v in KNOWN.items())

def sweep(seed:int=SEED, attempts:int=ATTEMPTS) -> dict:
  rng, ctx, home = random.Random(seed), z3.Context(), {}
  index:dict[int, int] = {}
  for i, (p, _) in enumerate(sym.patterns): index.setdefault(id(p), i)
  for name, pm in reversed(RULESETS): home.update({id(p): (name, pm) for p, _ in pm.patterns})  # the smallest ruleset holding the rule
  rule_ops = [pat_ops(p, set()) for p, _ in sym.patterns]
  res:dict = {"unsat": Counter(), "classes": Counter(), "rulesets": Counter(), "status": Counter(), "unsupported": Counter(), "phase": Counter(),
              "by_rule": defaultdict(Counter), "sat": [], "listed": [], "dtype": [], "drift": [], "crash": [], "instances": 0, "edge": 0}
  seen:set[UOp] = set()
  def lap(phase:str, t:float) -> float:
    res["phase"][phase] += (now:=time.perf_counter()) - t
    return now
  def run(raw:UOp, pm:PatternMatcher, edge:bool) -> None:
    t = time.perf_counter()
    lhs, why = reachable(raw, pm)
    t = lap("norm", t)
    if lhs is None or lhs in seen:
      if not edge: res["status"][why or "duplicate"] += 1
      return
    seen.add(lhs)
    try: f = fire(pm, lhs)
    except Exception as e:
      res["crash"].append(f"{render(lhs)}: {type(e).__name__}: {e}"[:300])
      return
    t = lap("fire", t)
    if f is None:
      if not edge: res["status"]["no-fire"] += 1
      return
    j, rhs = index[id(f[0])], f[1]
    res["instances"] += 1
    res["edge"] += edge
    if rhs.dtype != lhs.dtype and not rhs.is_invalid:
      res["dtype"].append(f"{rule_name(j)}: {render(lhs)} :{dname(lhs.dtype)} -> {render(rhs)} :{dname(rhs.dtype)}")
    try: v = check(lhs, rhs, ctx)
    except Unsupported as e:
      res["unsupported"][str(e).split(" of ")[0]] += 1
      res["by_rule"][j]["unsupported"] += 1
      return
    except Exception as e:
      res["crash"].append(f"check {render(lhs)} -> {render(rhs)}: {type(e).__name__}: {e}"[:300])
      return
    finally: t = lap("solve", t)
    status = v.status if v.status != "sat" else "known" if known(j, v.kind) else v.kind if v.kind in LISTED else "sat"
    res["status"][status] += 1
    res["by_rule"][j][status] += 1
    if v.status == "unsat":
      res["unsat"][j] += 1
      res["rulesets"][home[id(f[0])][0]] += 1
      for c in classes(rule_ops[j], lhs): res["classes"][c] += 1
    elif v.status == "sat":
      rec = {"rule": rule_name(j), "status": status, "kind": v.kind, **(v.cex or {})}
      try: rec["folded"] = f"{concrete(lhs, v.assign or {})} vs {concrete(rhs, v.assign or {})}"
      except Exception as e: rec["folded"] = f"{type(e).__name__}: {e}"
      res["sat" if status == "sat" else "listed"].append(rec)
    try:
      if (g:=graph_rewrite(lhs, sym)).dtype != lhs.dtype and not g.is_invalid:
        res["drift"].append(f"{render(lhs)} :{dname(lhs.dtype)} => {render(g)} :{dname(g.dtype)}")
    except Exception as e: res["crash"].append(f"graph_rewrite {render(lhs)}: {type(e).__name__}: {e}"[:300])
    lap("drift", t)
  for i, (p, _) in enumerate(sym.patterns):
    pm = home[id(p)][1]
    for _ in range(attempts):
      t = time.perf_counter()
      try: raw = Gen(rng).gen(p, SUPPORTED)
      except Exception: raw = None
      if raw is None:
        res["status"]["no-instance"] += 1
        lap("gen", t)
        continue
      edges = [w for w in dict.fromkeys(widen(raw, how) for how in ("both", "low", "high")) if w is not raw]
      lap("gen", t)
      unknown = res["status"]["unknown"]
      run(raw, pm, False)
      for w in edges:  # the same instance at the dtype edges, unless z3 gave up on this shape (it would only time out again)
        if res["status"]["unknown"] > unknown: break
        run(w, pm, True)
  return res

def finding(s:dict) -> str:
  why = ("" if s["rhs_defined"] is True else ", RHS undefined") + ("" if s["rhs_no_signed_overflow"] is True else ", RHS overflows")
  return (f"{s['rule']} [{s['kind']}, weak {s['weak']}]: {s['lhs']} -> {s['rhs']} with {s['inputs']} ({s['leaves']}): "
          f"{s['lhs_val']} vs {s['rhs_val']}{why}, tinygrad folds {s['folded']}")

def report(res:dict) -> str:
  phase = ", ".join(f"{k} {v:.1f}s" for k, v in res["phase"].items())
  lines = [f"rewrite soundness: {len(res['unsat'])} rules proven on {sum(res['unsat'].values())} UNSAT instances of {res['instances']} fired "
           f"({res['edge']} at the dtype edges) in {res.get('seconds', 0):.1f}s cpu ({phase})",
           f"  status {dict(res['status'])} | rulesets {dict(res['rulesets'])}",
           f"  classes {dict(sorted(res['classes'].items()))} | unsupported {dict(res['unsupported'])} | crash {len(res['crash'])} "
           f"| drift {len(res['drift'])}"]
  lines += [f"  SAT {finding(s)}" for s in res["sat"]] + [f"  {s['status'].upper()} {finding(s)}" for s in res["listed"][:8]]
  lines += [f"  DTYPE {d}" for d in res["dtype"]] + [f"  DRIFT {d}" for d in res["drift"][:8]] + [f"  CRASH {c}" for c in res["crash"][:8]]
  return "\n".join(lines)

@unittest.skipUnless(HAS_Z3, "z3 is required")
class TestRewriteSoundness(unittest.TestCase):
  def test_live_rules_are_sound(self):
    st = time.process_time()  # cpu time of this process (z3 included): the budget holds however loaded the machine is
    res = sweep()
    res["seconds"] = time.process_time() - st
    print("\n" + report(res))
    errs = [f"{len(res['sat'])} unsound rewrites (SAT)"] if res["sat"] else []
    if res["dtype"]: errs.append(f"{len(res['dtype'])} one-step rewrites changed the dtype")
    if res["crash"]: errs.append(f"{len(res['crash'])} crashes")
    if len(res["unsat"]) < 50: errs.append(f"only {len(res['unsat'])} rules proven, need >= 50")
    if sum(res["unsat"].values()) < 500: errs.append(f"only {sum(res['unsat'].values())} UNSAT instances, need >= 500")
    if missing:=[c for c in CLASSES if not res["classes"][c]]: errs.append(f"rule classes not covered: {missing}")
    if res["seconds"] >= BUDGET_S: errs.append(f"sweep took {res['seconds']:.1f}s, budget is {BUDGET_S}s")
    self.assertEqual(errs, [])

@unittest.skipUnless(HAS_Z3, "z3 is required")
class TestEncodingMatchesFolder(unittest.TestCase):
  def test_encoding_matches_constant_folding(self):
    """no false positive rests on the encoding: at random points it must agree with tinygrad's own constant folder, Invalid lanes included"""
    rng, ctx, bad, order = random.Random(SEED), z3.Context(), [], []
    seen:Counter[str] = Counter()
    def same(a:Any, b:Any) -> bool: return a is b or (a is not Invalid and b is not Invalid and a == b)
    for p, _ in sym.patterns:
      if (u:=Gen(rng).gen(p, SUPPORTED)) is None or u.is_invalid: continue
      memo:dict[UOp, Term] = {}
      try: t = Enc(ctx, memo, [])(u)
      except Unsupported: continue
      for _ in range(3):
        pt = {x: (bool if x.dtype == dtypes.bool else int)(rng.randint(int(x.vmin), int(x.vmax))) for x in leaves(u)}
        subs = [(memo[x].val, z3.BoolVal(v, ctx) if x.dtype == dtypes.bool else z3.IntVal(v, ctx)) for x, v in pt.items()]
        ok, df, nf, val = [z3.simplify(z3.substitute(e, *subs) if subs else e) for e in (t.ok, t.df, t.nf, t.val)]
        if not (z3.is_true(df) and z3.is_true(nf)):
          seen["undefined"] += 1
          continue
        got = _pyval(val) if z3.is_true(ok) else Invalid if z3.is_false(ok) else "?"
        try: want = concrete(u, pt)
        except Exception: want = "?"
        if isinstance(got, str) or isinstance(want, str):
          seen["not folded"] += 1
          continue
        seen["checked"] += 1
        if same(got, want): continue
        # a compare that meets a bare Invalid folds by rewrite order (TestKnownRuleBugs.test_invalid_compare_stays_invalid): there tinygrad
        # disagrees with itself, and z3 must agree with the folder when the expression is rewritten before its leaves are substituted
        if any(x.op in CMP and any(y.is_invalid for y in nodes(x)) for x in nodes(u)):
          try: alt = concrete(graph_rewrite(u, sym), pt)
          except Exception: alt = "?"
          if same(got, alt):
            seen["order-dependent"] += 1
            order.append(f"{render(u)} at {({render(k):v for k,v in pt.items()})}: z3 {got}, tinygrad {want} or {alt}")
            continue
        bad.append(f"{render(u)} :{dname(u.dtype)} at {({render(k):v for k,v in pt.items()})}: z3 {got}, tinygrad {want}")
    print(f"\nencoding vs constant folder: {dict(seen)}" + "".join(f"\n  order-dependent {o}" for o in order[:4]))
    self.assertGreaterEqual(seen["checked"], 150)
    self.assertEqual(bad, [])

# *** mutation testing: an injected bug must be SAT with a counterexample (RED), the live rule must stay UNSAT (GREEN) ***

def guard_mutant(**patch:Any) -> tuple[PatternMatcher, PatternMatcher]:
  """the live rules whose code calls one of the patched guards, unmodified and with the guard replaced"""
  hit = [(p, f) for p, f in sym.patterns if isinstance(f, types.FunctionType) and set(patch) & set(f.__code__.co_names)]
  mut = [(p, types.FunctionType(f.__code__, {**f.__globals__, **patch}, f.__name__, f.__defaults__, f.__closure__)) for p, f in hit]
  return PatternMatcher(hit), PatternMatcher(mut)

def inv() -> UPat: return UPat(Ops.CONST, arg=Invalid)

@unittest.skipUnless(HAS_Z3, "z3 is required")
class TestRewriteSoundnessMutations(unittest.TestCase):
  def red_green(self, lhs:UOp, bad:PatternMatcher, good:PatternMatcher|None=None, kinds:tuple[str, ...]=("value", "validity", "undefined")):
    self.assertIsNotNone(f:=fire(bad, lhs), f"injected rule did not fire on {render(lhs)}")
    assert f is not None
    v = check(lhs, f[1])
    print(f"\nRED   {self._testMethodName}: {render(lhs)} -> {render(f[1])}: {v.status} [{v.kind}] {v.cex}")
    self.assertEqual(v.status, "sat")
    self.assertIn(v.kind, kinds)
    if v.kind not in ("overflow", "weak-range"):  # tinygrad's own constant folder disagrees at the counterexample too
      assert v.assign is not None
      self.assertNotEqual(concrete(lhs, v.assign), concrete(f[1], v.assign))
    for pm in ([good] if good is not None else []) + [sym]:
      g = fire(pm, lhs)
      w = check(lhs, g[1]) if g is not None else None
      print(f"GREEN {self._testMethodName}: {render(lhs)} -> {render(g[1]) if g is not None else 'no rewrite'}: {w.status if w else 'ok'}")
      if g is not None and w is not None: self.assertEqual(w.status, "unsat", f"live rule unsound: {render(lhs)} -> {render(g[1])} {w.cex}")

  # live guards removed from the real rules
  def test_guard_can_lossless_cast(self):
    good, bad = guard_mutant(can_lossless_cast=lambda a,b: True)
    x = UOp.variable("x", -1000, 1000, dtypes.int32)
    self.red_green(x.cast(dtypes.int8).cast(dtypes.int32), bad, good)
  def test_guard_fits_const_fold(self):
    good, bad = guard_mutant(fits=lambda x,v: True)
    self.red_green((UOp.variable("x", -128, 127, dtypes.int8) + 100) + 100, bad, good, kinds=("overflow",))
  def test_guard_no_overflow_combine_terms(self):
    good, bad = guard_mutant(no_overflow=lambda u: True)
    x, y = UOp.variable("x", -128, 127, dtypes.int8), UOp.variable("y", -128, 127, dtypes.int8)
    self.red_green((y + x*50) + x*50, bad, good, kinds=("overflow",))

  # hand written wrong rules
  def test_neg_div_identity(self):
    bad = PatternMatcher([(UPat.var("x") // UPat(Ops.CONST, arg=-1), lambda x: x)])
    self.red_green(UOp.variable("x", -100, 100, dtypes.int8) // -1, bad)
  def test_drop_gate(self):
    bad = PatternMatcher([(UPat.var("c").where(UPat.var("x"), inv()), lambda c,x: x)])
    self.red_green(UOp.variable("b", False, True, dtypes.bool).where(UOp.variable("x", 0, 100, dtypes.int32), UOp.invalid()), bad)
  def test_mod_ignores_negative(self):
    bad = PatternMatcher([(UPat.var("x") % UPat.cvar("c"), lambda x,c: x if x.vmax < c.arg else None)])
    self.red_green(UOp.variable("x", -5, 5, dtypes.int8) % 8, bad)
  def test_shift_roundtrip(self):
    one = UPat(Ops.CONST, arg=1)
    bad = PatternMatcher([(UPat.var("x").alu(Ops.SHR, one).alu(Ops.SHL, one), lambda x: x)])
    x = UOp.variable("x", 0, 255, dtypes.uint8)
    self.red_green(x.alu(Ops.SHR, UOp.const(1)).alu(Ops.SHL, UOp.const(1)), bad)
  def test_bitcast_compare(self):
    bad = PatternMatcher([(UPat(Ops.BITCAST, src=(UPat.var("x"),)) < UPat.cvar("c"), lambda x,c: x < c)])
    self.red_green(UOp(Ops.BITCAST, src=(UOp.variable("x", -128, 127, dtypes.int8),), arg=dtypes.uint8) < 100, bad)
  def test_where_flip_without_swap(self):
    bad = PatternMatcher([(UPat.var("c", dtypes.bool).logical_not().where(UPat.var("t"), UPat.var("f")), lambda c,t,f: c.where(t, f))])
    b = UOp.variable("b", False, True, dtypes.bool)
    self.red_green(b.logical_not().where(UOp.variable("t", 0, 10, dtypes.int16), UOp.variable("f", 20, 30, dtypes.int16)), bad)
  def test_div_chain_negative(self):
    bad = PatternMatcher([((UPat.var("x") // UPat.cvar("c1")) // UPat.cvar("c2"), lambda x,c1,c2: x // (c1.arg*c2.arg))])
    self.red_green((UOp.variable("x", -100, 100, dtypes.int32) // 2) // -2, bad)
  def test_div_compare_negative(self):
    bad = PatternMatcher([((UPat.var("x") // UPat.cvar("d")) < UPat.cvar("c"), lambda x,d,c: x < c.arg*d.arg)])
    self.red_green((UOp.variable("x", -50, 50) // -3) < 2, bad)

  # a RHS that runs a WHERE arm the LHS may skip is listed as a speculation, a wrong value in the same shape is not
  def test_hoist_out_of_where_is_speculation(self):
    b, a, i32 = UOp.variable("b", False, True, dtypes.bool), UOp.variable("a", 0, 10, dtypes.int32), dtypes.int32
    q = UOp.const(127, i32) // a
    lhs = b.where(q, UOp.const(0, i32))
    self.assertEqual((v:=check(lhs, q * b.cast(i32))).kind, "speculation", v.cex)  # same value wherever the LHS divides
    self.assertEqual((v:=check(lhs, q)).status, "sat")
    self.assertNotEqual(v.kind, "speculation", v.cex)

# *** known rule bugs on master: they pin the bug and must flip to unexpected success once it is fixed ***

def invalid_where_drift(pm:PatternMatcher) -> list[str]:
  """Invalid.where(a, b) with a strong a (pad fill): rewriting must keep the strong dtype (mirrors TestInvalidFill.test_strong_invalid)"""
  c, g, bad = UOp.variable("f", 0, 1) < 1, UOp.variable("g", 0, 1) < 1, []
  for dt in (dtypes.uint8, dtypes.int32):
    inner = UOp.invalid().where(UOp.const(2, dt), UOp.const(0))
    for choice in (inner, c.where(inner, UOp.const(3)), c.where(UOp.const(3), inner)):
      for node in (choice, g.where(choice, UOp.const(7)), g.where(UOp.const(7), choice)):
        if (r:=graph_rewrite(node, pm)).dtype != dt: bad.append(f"{render(node)} :{dname(dt)} => {render(r)} :{dname(r.dtype)}")
  return bad

def weak_cases(committed:bool) -> list[tuple[UOp, UOp, tuple[int, ...]]]:
  """compare/max/div/mod against a weak constant that does not fit the dtype, or (committed) against the value the renderer emits for it"""
  x, y = UOp.variable("x", 0, 255, dtypes.uint8), UOp.variable("y", -128, 127, dtypes.int8)
  def k(v:int, dt:DType) -> int: return wrap_py(v, dt) if committed else v
  xs, ys, u8, i8 = (0, 16, 200, 255), (-128, 0, 127), dtypes.uint8, dtypes.int8
  return [(x, x < k(-56, u8), xs), (x, x.eq(k(-1, u8)), xs), (x, x < k(300, u8), xs), (x, x.maximum(k(-117, u8)), xs),
          (x, (x // k(-1, u8)) < 1, xs), (x, (x % k(-3, u8)) < 1, xs), (y, y < k(128, i8), ys)]

def fold_mismatch(cases:list[tuple[UOp, UOp, tuple[int, ...]]]) -> list[str]:
  """graph_rewrite(sym) (vmin/vmax) and the constant folder (exec_alu) must give the same value at every point"""
  bad = []
  for v, e, points in cases:
    r = graph_rewrite(e, sym)
    for pt in points:
      if (a:=concrete(e, {v: pt})) != (b:=concrete(r, {v: pt})):
        bad.append(f"{render(e)} at {render(v)}={pt}: folds {a}, sym gives {render(r)} = {b}")
  return bad

def invalid_compare() -> tuple[UOp, UOp, UOp, list[UOp]]:
  y, yu, b, inv = UOp.variable("y", 2, 10), UOp.variable("yu", 2, 70000, dtypes.uint32), UOp.variable("b", False, True, dtypes.bool), UOp.invalid()
  return y, yu, b, [inv < y, y.alu(Ops.CMPLT, inv), inv.eq(y), inv.ne(y), inv < yu, inv < UOp.const(65539, dtypes.uint32), inv < inv, inv.eq(inv)]

def cast_add_overflows(x:UOp, dt:DType) -> list[str]:
  """(x + c).cast(dt) only wraps: a signed add a rewrite makes of it must keep its range in dt (no_overflow, the invariant of symbolic.py)"""
  r = graph_rewrite((x + 1000).cast(dt), sym)
  return [f"{render(n)} :{dname(n.dtype)} in [{n.vmin}, {n.vmax}]" for n in nodes(r) if n.op is Ops.ADD and n.dtype in SINTS and not no_overflow(n)]

def invalid_compare_folds() -> list[str]:
  """a compare that meets Invalid is Invalid (exec_alu and the gate lift of pm_data_invalid agree), whatever the rewrite order"""
  y, yu, b, cases = invalid_compare()
  bad = [f"{render(e)} => {render(r)}" for e in cases if not (r:=graph_rewrite(e, sym)).is_invalid]
  gated = b.where(y.cast(dtypes.uint32), UOp.invalid()) < yu  # substituting b=False folds the gate away before the compare is folded
  if (v:=concrete(gated, {b: False, y: 3, yu: 70000})) is not Invalid: bad.append(f"{render(gated)} at b=False: folds {v}")
  return bad

def where_add(lo:int) -> tuple[UOp, dict[UOp, Any]]:
  """(y + (b ? t : -1)) + (b ? tt : lo) on int32, no add overflows: where b is False and y is 1 the sum is lo"""
  b, y = UOp.variable("b", False, True, dtypes.bool), UOp.variable("y", 1, 2, dtypes.int32)
  t, tt = UOp.variable("t", 0, 1000, dtypes.int32), UOp.variable("tt", 0, 1000, dtypes.int32)
  return (y + b.where(t, UOp.const(-1))) + b.where(tt, UOp.const(lo)), {b: False, y: 1, t: 0, tt: 0}

def where_shift(amt:int) -> tuple[UOp, UOp]:
  """(b ? 5 : 7) << (b ? amt : 3) on weakint: 7<<3 = 56 where b is False, whatever amt is"""
  b = UOp.variable("b", False, True, dtypes.bool)
  return b, b.where(UOp.const(5), UOp.const(7)) << b.where(UOp.const(amt), UOp.const(3))

class TestKnownRuleBugs(unittest.TestCase):
  @unittest.expectedFailure  # TODO: pad fill: Invalid.where(a, b) must keep the strong dtype of a
  def test_invalid_where_keeps_strong_dtype(self):
    self.assertEqual(invalid_where_drift(symbolic), [])
  # TODO: vmin/vmax read a weak constant exactly while exec_alu and the renderer commit it to the dtype (x:uint8 < -56 is x < 200 on device)
  @unittest.expectedFailure
  def test_weak_const_fold_matches_range_analysis(self):
    self.assertEqual(fold_mismatch(weak_cases(committed=False)), [])
  def test_weak_const_in_range_agrees(self):
    self.assertEqual(fold_mismatch(weak_cases(committed=True)), [])
  # TODO: a compare that meets Invalid folds to a bool: range analysis reads a bare Invalid as a bool in [False, True] (Invalid<y is True),
  # and the zero folds x<x, x==x run before the constant folder (Invalid only propagates through non compares) so Invalid<Invalid is False
  @unittest.expectedFailure
  def test_invalid_compare_stays_invalid(self):
    self.assertEqual(invalid_compare_folds(), [])
  def test_invalid_compare_control(self):
    """the constant folder and the gate lift already keep the Invalid lane"""
    y, yu, b, _ = invalid_compare()
    self.assertTrue(graph_rewrite(UOp.invalid() < 5, sym).is_invalid)
    r = graph_rewrite(b.where(y.cast(dtypes.uint32), UOp.invalid()) < yu, sym)
    self.assertIs(concrete(r, {b: False, y: 3, yu: 70000}), Invalid)
    self.assertIs(concrete(r, {b: True, y: 3, yu: 70000}), True)
  # TODO: (x:weakint + c).cast(sint) -> x.cast(sint) + c has no range guard: the add in sint overflows where the cast of the sum only wraps
  @unittest.expectedFailure
  def test_cast_add_keeps_no_overflow(self):
    bad = cast_add_overflows(UOp.variable("x", -2**20, 2**20), dtypes.int16)
    self.assertEqual(bad + cast_add_overflows(UOp.variable("x", 0, 2**31), dtypes.int32), [])
  def test_cast_add_control(self):
    """the same rewrite of an index that fits the dtype keeps the invariant"""
    x = UOp.variable("x", -2**20, 2**20)
    self.assertIs(graph_rewrite((x + 1000).cast(dtypes.int32), sym).op, Ops.ADD)
    self.assertEqual(cast_add_overflows(x, dtypes.int32), [])
  # TODO: (y + c.where(t, f)) + c.where(tt, ff) -> y + c.where(t+tt, f+ff) guards no_overflow on the WHERE, not on its sum with y: f+ff of two
  # weak constants is exact and wraps when committed to the dtype (-1 + -2**31 is 2**31-1), so range analysis misses the value and folds a compare
  @unittest.expectedFailure
  def test_where_add_keeps_no_overflow(self):
    s, pt = where_add(-2**31)
    self.assertIs(concrete(s < -2**31 + 1, pt), True)  # (1 + -1) + -2**31
    self.assertIs(concrete(graph_rewrite(s < -2**31 + 1, sym), pt), True)
  def test_where_add_control(self):
    """the same rewrite with constants whose sum fits the dtype"""
    s, pt = where_add(-1000)
    self.assertEqual(sum(x.op is Ops.WHERE for x in nodes(graph_rewrite(s, sym))), 1)  # the two WHEREs merged into one
    self.assertIs(concrete(graph_rewrite(s < -999, sym), pt), True)
  # TODO: a rule pushes the shift into both arms of the WHERE and exec_alu folds 5<<-100 with python's <<, which raises (its divisions are
  # total: cdiv(x, 0) is 0), so the rewrite of a program that is defined where b is False crashes
  @unittest.expectedFailure
  def test_shift_by_negative_amount_folds(self):
    b, u = where_shift(-100)
    self.assertEqual(concrete(graph_rewrite(u, sym), {b: False}), 56)
  def test_shift_by_negative_amount_control(self):
    """the same rewrite with amounts in range"""
    b, u = where_shift(1)
    r = graph_rewrite(u, sym)
    self.assertEqual((concrete(r, {b: False}), concrete(r, {b: True})), (56, 10))

if __name__ == "__main__":
  unittest.main()
