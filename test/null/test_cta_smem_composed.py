import unittest
from unittest import mock
from tinygrad import Tensor, Device, dtypes
from tinygrad.uop.ops import Ops
from tinygrad.codegen import to_program, to_program_cache, CTA_STATS
from tinygrad.codegen.late import cta_smem
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.helpers import Target, Context, TC_CTA_SMEM, TC_CTA_GUARD

def cuda_renderer(arch:str) -> CUDARenderer:
  # render only, nvrtc is not needed to produce the source
  with mock.patch("tinygrad.runtime.support.compiler_cuda.NVRTCCompiler", **{"return_value.compile_cached.return_value": b""}):
    return CUDARenderer(Target("CUDA", arch=arch))

def render(out:Tensor, ren, **ctx) -> tuple[dict[str, int], str]:
  # drop compiled programs: a GEMM rendered before under the same config would skip the CTA pass and count nothing
  to_program_cache.clear()
  before = dict(CTA_STATS)
  (ast,) = [k.src[0] for k in out.schedule_linear().src if k.src and k.src[0].op is Ops.SINK]
  with Context(**ctx): src = next(s.arg for s in to_program(ast, ren).src if s.op is Ops.SOURCE)
  return {k:CTA_STATS[k]-before[k] for k in CTA_STATS}, src

def swiglu(M=1024, K=1024, N=2048) -> Tensor:
  x, wg, wu = Tensor.empty(M, K, dtype=dtypes.half), Tensor.empty(K, N, dtype=dtypes.half), Tensor.empty(K, N, dtype=dtypes.half)
  return (x@wg).silu() * (x@wu)

class TestCTASmemComposed(unittest.TestCase):
  def setUp(self): self.ren = cuda_renderer("sm_80")

  def test_defaults_off(self):
    # everything here is opt-in: TC_CTA_SMEM=0 and the guard default (2) never takes paired reductions
    self.assertEqual(TC_CTA_SMEM.value, 0)
    self.assertEqual(TC_CTA_GUARD.value, 2)

  def test_default_swiglu_is_untouched(self):
    stats, src = render(swiglu(), self.ren)
    self.assertEqual(stats, {"eligible": 0, "declined": 0, "fallback": 0})
    self.assertNotIn("cp.async", src)
    self.assertNotIn("__shared__", src)

  def test_guard2_declines_paired_reductions(self):
    stats, src = render(swiglu(), self.ren, TC_CTA_SMEM=2)
    self.assertEqual(stats["declined"], 1)
    self.assertNotIn("cp.async", src)

  def test_guard4_accepts_then_falls_back(self):
    stats, src = render(swiglu(), self.ren, TC_CTA_SMEM=2, TC_CTA_GUARD=4)
    self.assertEqual((stats["eligible"], stats["fallback"]), (1, 1))
    self.assertNotIn("cp.async", src)
    self.assertEqual(src, render(swiglu(), self.ren)[1])

  def test_guard5_stages_both_reductions(self):
    stats, src = render(swiglu(), self.ren, TC_CTA_SMEM=2, TC_CTA_GUARD=5)
    self.assertEqual((stats["eligible"], stats["fallback"]), (1, 0))
    self.assertIn("cp.async.cg.shared.global", src)
    self.assertIn("__shared__", src)

  def test_mode3_stages_gate_and_up_together(self):
    # one K loop feeds both WMMA sets: the shared x tile and the two weight tiles go through one cp.async pipeline with ldmatrix
    stats, src = render(swiglu(), self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=5)
    self.assertEqual((stats["eligible"], stats["fallback"]), (1, 0))
    self.assertTrue(cta_smem.LAST["engaged"])
    self.assertEqual(len(cta_smem.LAST["tiles"]), 3)
    self.assertGreater(cta_smem.LAST["ldm_x4"], 0)
    for s in ("ldmatrix.sync.aligned.m8n8.x4", "cp.async.cg.shared.global", "__shared__"): self.assertIn(s, src)
    self.assertNotEqual(src, render(swiglu(), self.ren, TC_CTA_SMEM=2, TC_CTA_GUARD=5)[1])

  def test_mode3_gate_and_up_tile_fits_registers(self):
    # two accumulator sets: no 128x128 CTA tile with 64x64 warp tiles (4 warps)
    render(swiglu(M=4096), self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=5)
    self.assertTrue(cta_smem.LAST["engaged"])
    self.assertFalse(cta_smem.LAST["threads"] == 128 and all(t["H"] == 128 for t in cta_smem.LAST["tiles"]))

  def test_guard7_gate_and_up_tile_by_grid(self):
    # TC_CTA_GUARD=7: a fused gate*up takes 64x64 CTA tiles below 16 CTAs per SM (sm_80: 108 SMs) and 128x64 at or above it
    for M, bm, bn in ((512, 64, 64), (2048, 128, 64)):
      render(swiglu(M=M, N=14336), self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=7)
      self.assertTrue(cta_smem.LAST["engaged"])
      self.assertEqual((cta_smem.LAST["tiles"][0]["H"], cta_smem.LAST["tiles"][1]["W"]), (bm, bn))
    # TC_CTA_GUARD=6 keeps the 64x128 tile
    render(swiglu(M=512, N=14336), self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=6)
    self.assertEqual((cta_smem.LAST["tiles"][0]["H"], cta_smem.LAST["tiles"][1]["W"]), (64, 128))

  def test_guard8_projection_tile_by_tail_wave(self):
    # TC_CTA_GUARD=8 retiles a 128x128 projection to 128x64 only when its grid leaves the last 2-CTA/SM wave of 108 SMs < 85% full
    for M, N, guard, tile in ((2048, 4096, 7, (128, 128)), (2048, 4096, 8, (128, 64)), (2048, 6144, 8, (128, 128)), (512, 4096, 8, (64, 128))):
      render(Tensor.empty(M, 4096, dtype=dtypes.half)@Tensor.empty(4096, N, dtype=dtypes.half), self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=guard)
      self.assertTrue(cta_smem.LAST["engaged"])
      self.assertEqual((cta_smem.LAST["tiles"][0]["H"], cta_smem.LAST["tiles"][1]["W"]), tile, (M, N, guard))

  def test_guard5_single_gemm_matches_guard2(self):
    a, b = Tensor.empty(1024, 1024, dtype=dtypes.half), Tensor.empty(1024, 2048, dtype=dtypes.half)
    _, src2 = render(a@b, self.ren, TC_CTA_SMEM=3)
    _, src5 = render(a@b, self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=5)
    for src in (src2, src5): self.assertIn("ldmatrix", src)

  def test_small_weights_are_not_projections(self):
    # level 4+ paired reductions need a dense weight with both dims >= 1024
    stats, _ = render(swiglu(M=1024, K=512, N=512), self.ren, TC_CTA_SMEM=2, TC_CTA_GUARD=5)
    self.assertEqual(stats["declined"], 1)

  def test_bf16_loads_vectorize(self):
    # VEC_EXTRA folds CUDA bf16 loads/stores into nv_bfloat164 like half4 (O23I: the bf16 lm_head GEMV ran 3.7x slower with scalar loads)
    for vec in (0, 1):
      _, src = render(Tensor.empty(1, 4096, dtype=dtypes.bfloat16)@Tensor.empty(4096, 4096, dtype=dtypes.bfloat16), self.ren, VEC_EXTRA=vec)
      self.assertEqual("(*((nv_bfloat164*)" in src, bool(vec), vec)

def rms_norm(x:Tensor, g:Tensor) -> Tensor:
  return (x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-5).rsqrt()).cast(x.dtype) * g

def gemm_kernels(out:Tensor, ren, **ctx) -> tuple[int, str]:
  # schedule under ctx (the prepare rule reads it), return the kernel count and the source of the last (GEMM) kernel
  # the prepare rule asks Device for the renderer: patch that attribute, compiled pattern functions keep their own copy of module globals
  to_program_cache.clear()
  with Context(**ctx):
    with mock.patch.object(Device, "renderer_for", return_value=ren):
      asts = [k.src[0] for k in out.schedule_linear().src if k.src and k.src[0].op is Ops.SINK]
    return len(asts), next(s.arg for s in to_program(asts[-1], ren).src if s.op is Ops.SOURCE)

class TestCTASmemNormOperand(unittest.TestCase):
  # TC_CTA_GUARD=6 realizes a fused RMSNorm operand before the projection so the GEMM is the standalone one (ldmatrix fragments)
  def setUp(self):
    self.ren = cuda_renderer("sm_80")
    self.x, self.g = Tensor.empty(1024, 1024, dtype=dtypes.half), Tensor.empty(1024, dtype=dtypes.half)
    self.w = Tensor.empty(1024, 2048, dtype=dtypes.half)

  def test_guard5_fuses_the_norm(self):
    # the norm scale is applied per fragment element: the activation fragments are built from scalar loads, not ldmatrix
    n, src = gemm_kernels(rms_norm(self.x, self.g) @ self.w, self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=5)
    self.assertEqual(n, 2)
    self.assertFalse("__ldm_x4<half8>(buf1" in src, "activation fragments should not use ldmatrix")

  def test_guard6_gemm_matches_standalone(self):
    n, src = gemm_kernels(rms_norm(self.x, self.g) @ self.w, self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=6)
    self.assertEqual(n, 3)
    self.assertTrue("__ldm_x4<half8>(buf1" in src, "activation fragments should use ldmatrix")
    plain = Tensor.empty(1024, 1024, dtype=dtypes.half)
    self.assertTrue(src == gemm_kernels(plain @ self.w, self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=6)[1], "GEMM differs from the standalone one")

  def test_guard6_siblings_share_one_norm(self):
    h, wu = rms_norm(self.x, self.g), Tensor.empty(1024, 2048, dtype=dtypes.half)
    n5, _ = gemm_kernels((h @ self.w).silu() * (h @ wu), self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=5)
    n6, _ = gemm_kernels((h @ self.w).silu() * (h @ wu), self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=6)
    self.assertEqual(n6, n5 + 1)

  def test_guard6_needs_cta_smem(self):
    # each call schedules a graph on fresh buffers: equal graphs are one UOp, and a scheduled one does not schedule again
    y5, y6 = (rms_norm(Tensor.empty(1024, 1024, dtype=dtypes.half), self.g) @ self.w for _ in range(2))
    self.assertEqual(gemm_kernels(y6, self.ren, TC_CTA_SMEM=0, TC_CTA_GUARD=6), gemm_kernels(y5, self.ren, TC_CTA_SMEM=0, TC_CTA_GUARD=5))

  def test_guard6_keeps_swiglu_down_projection(self):
    # silu(gate) * up has no broadcast row reduce: the down projection reads it as before
    def swiglu_down():
      a, b = Tensor.empty(1024, 1024, dtype=dtypes.half), Tensor.empty(1024, 1024, dtype=dtypes.half)
      return ((a @ self.w).silu() * (b @ self.w)) @ Tensor.empty(2048, 1024, dtype=dtypes.half)
    y5, y6 = swiglu_down(), swiglu_down()
    self.assertEqual(gemm_kernels(y6, self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=6)[0], gemm_kernels(y5, self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=5)[0])

def kernel_sources(outs:list[Tensor], ren, **ctx) -> list[str]:
  to_program_cache.clear()
  with Context(**ctx):
    with mock.patch.object(Device, "renderer_for", return_value=ren):
      asts = [k.src[0] for k in Tensor.schedule_linear(*outs).src if k.src and k.src[0].op is Ops.SINK]
    return [next(s.arg for s in to_program(a, ren).src if s.op is Ops.SOURCE) for a in asts]

class TestCTASmemBackward(unittest.TestCase):
  # TC_CTA_GUARD=9 realizes elementwise GEMM operands (backward casts / SiLU' products) and a GEMM fused into a row reduction
  def setUp(self): self.ren = cuda_renderer("sm_80")

  @staticmethod
  def norm_weight_grad() -> list[Tensor]:
    # sum over tokens of (a @ w) * b: the shape of a norm weight gradient over a dX GEMM whose input needs no gradient
    a, w, b = (Tensor.empty(*s, dtype=dtypes.bfloat16) for s in ((512, 1024), (1024, 1024), (512, 1024)))
    return [((a @ w).float() * b.float()).sum(0)]

  @staticmethod
  def mlp_grads() -> list[Tensor]:
    x, w1, w2 = (Tensor.empty(*s, dtype=dtypes.bfloat16) for s in ((512, 1024), (1024, 2048), (2048, 1024)))
    for t in (x, w1, w2): t.requires_grad = True
    with Context(TRAINING=1): ((x @ w1).float().silu().cast(dtypes.bfloat16) @ w2).float().square().mean().backward()
    return [x.grad, w1.grad, w2.grad]

  def test_guard8_fuses_gemm_into_row_reduction(self):
    srcs = kernel_sources(self.norm_weight_grad(), self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=8)
    self.assertEqual((len(srcs), sum("mma" in s for s in srcs)), (1, 0))

  def test_guard9_realizes_gemm_in_row_reduction(self):
    srcs = kernel_sources(self.norm_weight_grad(), self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=9)
    self.assertEqual(len(srcs), 2)
    self.assertEqual([s for s in srcs if "mma" in s and "__ldm_x4" in s], srcs[:1], "the GEMM should be its own ldmatrix kernel")

  def test_guard9_backward_gemms_use_ldmatrix(self):
    s8 = [s for s in kernel_sources(self.mlp_grads(), self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=8) if "mma" in s]
    s9 = [s for s in kernel_sources(self.mlp_grads(), self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=9) if "mma" in s]
    self.assertEqual(len(s8), len(s9))
    self.assertLess(sum("__ldm_x4" in s for s in s8), len(s8))
    self.assertTrue(all("__ldm_x4" in s for s in s9), "every forward/backward GEMM should load fragments with ldmatrix")

  def test_guard9_needs_cta_smem(self):
    for f in (self.norm_weight_grad, self.mlp_grads):
      self.assertEqual(kernel_sources(f(), self.ren, TC_CTA_SMEM=0, TC_CTA_GUARD=9), kernel_sources(f(), self.ren, TC_CTA_SMEM=0, TC_CTA_GUARD=8))

if __name__ == '__main__':
  unittest.main()
