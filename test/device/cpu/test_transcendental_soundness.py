# Accuracy gate for the transcendental ops on the x86-64 CPU clang renderer. Each op runs on all 65536 float16 and bfloat16 bit patterns and on
# 10702 targeted float32 inputs, and each result is compared with numpy's float64 value rounded once to the dtype. A cell fails if its worst
# error is over BOUND[op] ULP, a zero has the wrong sign, or a NaN or an inf appears or goes missing. Cells master still gets wrong are
# expectedFailure, each under a comment naming the bug.
import functools, math, platform, unittest
from typing import Callable
import numpy as np
from tinygrad import Tensor, Device, dtypes
from tinygrad.dtype import DType
from tinygrad.helpers import Context, DEV
from tinygrad.renderer.cstyle import ClangRenderer

F16, BF16, F32 = dtypes.float16, dtypes.bfloat16, dtypes.float32
UINT = {F16: dtypes.uint16, BF16: dtypes.uint16, F32: dtypes.uint32}
# each op as (tinygrad, numpy float64 reference)
OPS:dict[str, tuple[Callable[[Tensor], Tensor], Callable[[np.ndarray], np.ndarray]]] = {
  "sin": (Tensor.sin, np.sin), "cos": (Tensor.cos, np.cos), "exp2": (Tensor.exp2, np.exp2), "log2": (Tensor.log2, np.log2),
  "sqrt": (Tensor.sqrt, np.sqrt), "recip": (Tensor.reciprocal, np.reciprocal), "round": (Tensor.round, np.round),
  "sinh": (Tensor.sinh, np.sinh), "cosh": (Tensor.cosh, np.cosh), "atan": (Tensor.atan, np.arctan)}
# worst error allowed, in ULP: at least 1 above the worst cell measured with every known bug fixed. reciprocal and round must be exact
BOUND = {"sin": 4, "cos": 4, "exp2": 2, "log2": 3, "sqrt": 4, "recip": 0, "round": 0, "sinh": 4, "cosh": 4, "atan": 4}
# the bounds hold for this renderer only: LLVM evaluates exp2 and log2 natively, and the x86 renderer rounds bfloat16 differently
CLANG_X86 = Device.DEFAULT == "CPU" and type(Device[Device.DEFAULT].renderer) is ClangRenderer and not DEV.interface.startswith("MOCK") \
  and platform.machine().lower() in {"x86_64", "amd64"}

def to_f64(b:np.ndarray, dt:DType) -> np.ndarray:
  if dt == F16: return b.view(np.float16).astype(np.float64)
  with np.errstate(invalid="ignore"):  # signaling NaNs raise on the cast
    return ((b.astype(np.uint32) << 16) if dt == BF16 else b).view(np.float32).astype(np.float64)

def ref_bits(v:np.ndarray, dt:DType) -> np.ndarray:
  # round float64 to dt once, to nearest even (numpy has no bfloat16, and going through float32 would round twice)
  if dt == F32: return v.astype(np.float32).view(np.uint32)
  sig, qmin = (11, -24) if dt == F16 else (8, -133)
  q = np.maximum(np.frexp(v)[1] - sig, qmin)
  r = np.where(np.isfinite(v), np.ldexp(np.rint(np.ldexp(v, -q)), q), v)
  return r.astype(np.float16).view(np.uint16) if dt == F16 else (r.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)

def ordered(u:np.ndarray, dt:DType) -> np.ndarray:
  # bit patterns to integers where neighbouring floats are 1 apart and -0.0 == 0.0
  u, s = u.astype(np.int64), 1 << (8 * dt.itemsize - 1)
  return np.where(u & s, s - u, u)

@functools.cache
def inputs(dt:DType) -> np.ndarray:
  if dt != F32: return np.arange(1 << 16, dtype=np.uint16)
  def f(v:float) -> int: return int(np.float32(v).view(np.uint32))
  # 0, subnormals, FLT_MIN, FLT_MAX, inf, NaN, every power of 2 and every single-bit subnormal
  pos = {0, 1, 2, 3, 0x400000, 0x7FFFFE, 0x7FFFFF, 0x800000, 0x800001, 0x7F7FFFFE, 0x7F7FFFFF, 0x7F800000, 0x7FC00000}
  pos |= {e << 23 for e in range(1, 255)} | {1 << k for k in range(23)}
  # neighbours of k*pi/4, where sin and cos switch quadrant, then large |x|, round ties, and the exp2/sinh/cosh overflow edges
  pos |= {f(k * math.pi / 4) + d for k in range(1, 64) for d in range(-2, 3)} | {f(v) + d for v in (1.0, 30.0) for d in range(-3, 4)}
  pos |= {f(2.0**e * c) for e in range(5, 128) for c in (1.1, 1.3, 1.5, 1.7, 1.9)}
  pos |= {f(v) + d for v in (0.5, 1.5, 2.5, 8388607.5, 8388608.0, 8388609.0, 16777216.0) for d in (-1, 0, 1)}
  pos |= {f(v) for v in (0.1, 0.25, 0.4, 0.49999997, 88.72284, 89.415985, 127.99999, 128.0, 126.0, 149.0, 149.5, 150.0)}
  # inputs that broke sqrt, sinh, cosh and atan, then a sweep across every exponent
  pos |= {0x01749150, 0x33000000, 0x41300000, 0x42ABE4B8, 0x42B17218, 0x42B2D4FC, 0x3ED413CD, 0x401A827A, 0x4535103B, 0x5F800000}
  pos |= set(range(0x10001, 0x7F800000, 0x7F800000 // 4093))
  return np.array(sorted(pos | {p | 0x80000000 for p in pos}), dtype=np.uint32)

def run(op:str, b:np.ndarray, dt:DType, mode:int) -> np.ndarray:
  with Context(TRANSCENDENTAL=mode): return OPS[op][0](Tensor(b, dtype=UINT[dt]).bitcast(dt)).bitcast(UINT[dt]).numpy()

def violations(op:str, dt:DType, mode:int) -> tuple[int, str]:
  b = inputs(dt)
  x, got = to_f64(b, dt), run(op, b, dt, mode)
  with np.errstate(all="ignore"): want = ref_bits(OPS[op][1](x), dt)
  g, w = to_f64(got, dt), to_f64(want, dt)
  ok = ~np.isnan(g) & ~np.isnan(w)
  ulp = np.where(ok, np.abs(ordered(got, dt) - ordered(want, dt)), 0)
  bad = {f"over {BOUND[op]} ULP": ulp > BOUND[op], "zeros with the wrong sign": ok & (g == 0) & (w == 0) & (np.signbit(g) != np.signbit(w)),
         "NaN mismatches": np.isnan(g) != np.isnan(w), "inf mismatches": ok & (np.isinf(g) != np.isinf(w))}
  lines = [f"{op} {dt.name} TRANSCENDENTAL={mode}: worst error {int(ulp.max())} ULP (bound {BOUND[op]}) over {len(b)} inputs"]
  for name, m in bad.items():
    if not m.any(): continue
    idx = np.nonzero(m)[0]
    ex = "; ".join(f"{op}({float(x[j])!r} = {int(b[j]):#0{2*dt.itemsize+2}x}) = {float(g[j])!r}, want {float(w[j])!r} ({int(ulp[j])} ULP)"
                   for j in idx[np.argsort(-ulp[idx], kind="stable")][:3])
    lines.append(f"  {int(m.sum())} {name}, e.g. {ex}")
  return sum(int(m.sum()) for m in bad.values()), "\n".join(lines)

@unittest.skipUnless(CLANG_X86, "bounds are measured on the x86-64 CPU clang renderer")
class TestTranscendentalSoundness(unittest.TestCase):
  def check(self, op:str, dt:DType, mode:int=1):
    n, msg = violations(op, dt, mode)
    self.assertEqual(n, 0, msg)

  # sin/cos lose the reduced argument near multiples of pi and pick the wrong quadrant for huge |x|:
  # sin(float32(8*pi)) = 0.0 (want 6.99e-07), cos(1.4688e30) = -0.7067 (want 0.7075)
  @unittest.expectedFailure
  def test_sin_f16(self): self.check("sin", F16)
  def test_sin_bf16(self): self.check("sin", BF16)
  @unittest.expectedFailure
  def test_sin_f32(self): self.check("sin", F32)
  @unittest.expectedFailure
  def test_cos_f16(self): self.check("cos", F16)
  @unittest.expectedFailure
  def test_cos_bf16(self): self.check("cos", BF16)
  @unittest.expectedFailure
  def test_cos_f32(self): self.check("cos", F32)

  # float16 exp2 returns 0 for every x < -22, but 2**x still rounds to a subnormal down to -25: exp2(-22.015625) = 0.0 (want 2.38e-07)
  @unittest.expectedFailure
  def test_exp2_f16(self): self.check("exp2", F16)
  def test_exp2_bf16(self): self.check("exp2", BF16)
  def test_exp2_f32(self): self.check("exp2", F32)

  # log2 of a negative subnormal below 2**-128 is -inf, not NaN: 1/x overflows to -inf, which is how log2 spots -0.0.
  # float16 passes here only because clang does __fp16 math in float
  def test_log2_f16(self): self.check("log2", F16)
  @unittest.expectedFailure
  def test_log2_bf16(self): self.check("log2", BF16)
  @unittest.expectedFailure
  def test_log2_f32(self): self.check("log2", F32)

  def test_sqrt_f16(self): self.check("sqrt", F16)
  def test_sqrt_bf16(self): self.check("sqrt", BF16)
  def test_sqrt_f32(self): self.check("sqrt", F32)
  # under TRANSCENDENTAL=2 sqrt is xpow(x, 0.5): up to 44 ULP off on tiny inputs, and sqrt(-0.0) = 0.0, sqrt(-inf) = inf (want -0.0, NaN)
  @unittest.expectedFailure
  def test_sqrt_f16_t2(self): self.check("sqrt", F16, 2)
  @unittest.expectedFailure
  def test_sqrt_bf16_t2(self): self.check("sqrt", BF16, 2)
  @unittest.expectedFailure
  def test_sqrt_f32_t2(self): self.check("sqrt", F32, 2)

  def test_recip_f16(self): self.check("recip", F16)
  def test_recip_bf16(self): self.check("recip", BF16)
  def test_recip_f32(self): self.check("recip", F32)

  # round gives -0.0 for tiny positive x, and adds 1 to odd integers from 2**(mantissa bits) up: round(float32(8388609)) = 8388610
  @unittest.expectedFailure
  def test_round_f16(self): self.check("round", F16)
  @unittest.expectedFailure
  def test_round_bf16(self): self.check("round", BF16)
  @unittest.expectedFailure
  def test_round_f32(self): self.check("round", F32)

  # sinh and cosh overflow early and sinh loses tiny inputs: cosh(float32(88.72284)) = inf (want 1.7e38), sinh(float16(2**-12)) = 0.0,
  # sinh(-0.0) = 0.0. atan(inf) = NaN, atan(-0.0) = 0.0 and atan(2**64) = 0.0 (want pi/2); with TRANSCENDENTAL=2 atan is NaN for many |x| > 14
  @unittest.expectedFailure
  def test_sinh_f16(self): self.check("sinh", F16)
  @unittest.expectedFailure
  def test_sinh_bf16(self): self.check("sinh", BF16)
  @unittest.expectedFailure
  def test_sinh_f32(self): self.check("sinh", F32)
  @unittest.expectedFailure
  def test_cosh_f16(self): self.check("cosh", F16)
  @unittest.expectedFailure
  def test_cosh_bf16(self): self.check("cosh", BF16)
  @unittest.expectedFailure
  def test_cosh_f32(self): self.check("cosh", F32)
  @unittest.expectedFailure
  def test_atan_f16(self): self.check("atan", F16)
  @unittest.expectedFailure
  def test_atan_bf16(self): self.check("atan", BF16)
  @unittest.expectedFailure
  def test_atan_f32(self): self.check("atan", F32)
  @unittest.expectedFailure
  def test_atan_f16_t2(self): self.check("atan", F16, 2)
  @unittest.expectedFailure
  def test_atan_bf16_t2(self): self.check("atan", BF16, 2)
  @unittest.expectedFailure
  def test_atan_f32_t2(self): self.check("atan", F32, 2)

@unittest.skipUnless(CLANG_X86, "bounds are measured on the x86-64 CPU clang renderer")
class TestReferenceSpotCheck(unittest.TestCase):
  # the gate trusts numpy's float64 libm: on a sample of every dtype's inputs, it must round to the same value as mpmath at 50 digits
  def test_reference_matches_mpmath(self):
    try: import mpmath
    except ImportError: self.skipTest("needs mpmath")
    fns = {"sin": mpmath.sin, "cos": mpmath.cos, "exp2": lambda v: mpmath.power(2, v), "log2": lambda v: mpmath.log(v, 2), "sqrt": mpmath.sqrt,
           "sinh": mpmath.sinh, "cosh": mpmath.cosh, "atan": mpmath.atan}
    def exact(v, dt:DType) -> float:
      # round straight to dt, to nearest even, with dt's subnormals and overflow
      if not isinstance(v, mpmath.mpf): return math.nan
      if v == 0 or not mpmath.isfinite(v): return float(v)
      sig, qmin, top = {F16: (11, -24, 16), BF16: (8, -133, 128), F32: (24, -149, 128)}[dt]
      q = max(int(mpmath.frexp(v)[1]) - sig, qmin)
      r = mpmath.ldexp(mpmath.nint(mpmath.ldexp(v, -q)), q)
      return math.copysign(math.inf, r) if abs(r) >= mpmath.ldexp(1, top) else float(r)
    for dt, step in ((F16, 64), (BF16, 64), (F32, 9)):
      b = inputs(dt)[::step]
      b = b[np.isfinite(to_f64(b, dt))]
      x = to_f64(b, dt)
      for op, fn in fns.items():
        with np.errstate(all="ignore"): want = ref_bits(OPS[op][1](x), dt)
        with mpmath.workdps(50): got = ref_bits(np.array([exact(fn(mpmath.mpf(float(v))), dt) for v in x]), dt)
        g, w = to_f64(got, dt), to_f64(want, dt)
        bad = np.nonzero((np.isnan(g) != np.isnan(w)) | (~np.isnan(g) & (ordered(got, dt) != ordered(want, dt))))[0]
        ex = "; ".join(f"x={float(x[j])!r} numpy {float(w[j])!r} mpmath {float(g[j])!r}" for j in bad[:5])
        self.assertEqual(len(bad), 0, f"{op} {dt.name}: {ex}")

if __name__ == "__main__":
  unittest.main()
