import unittest
from unittest import mock
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import Ops
from tinygrad.codegen import to_program, CTA_STATS
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.helpers import Target, Context, TC_CTA_SMEM, TC_CTA_GUARD, TC_CTA_SM89_NK

def cuda_renderer(arch:str) -> CUDARenderer:
  # render only, nvrtc is not needed to produce the source
  with mock.patch("tinygrad.runtime.support.compiler_cuda.NVRTCCompiler", **{"return_value.compile_cached.return_value": b""}):
    return CUDARenderer(Target("CUDA", arch=arch))

def render(out:Tensor, ren, **ctx) -> tuple[dict[str, int], str]:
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
    self.assertEqual(TC_CTA_SM89_NK.value, 3)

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

  def test_mode3_reenters_paired_reductions_as_mode2(self):
    stats, src = render(swiglu(), self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=5)
    self.assertEqual(stats["eligible"], 2)
    self.assertEqual(src, render(swiglu(), self.ren, TC_CTA_SMEM=2, TC_CTA_GUARD=5)[1])

  def test_guard5_single_gemm_matches_guard2(self):
    a, b = Tensor.empty(1024, 1024, dtype=dtypes.half), Tensor.empty(1024, 2048, dtype=dtypes.half)
    _, src2 = render(a@b, self.ren, TC_CTA_SMEM=3)
    _, src5 = render(a@b, self.ren, TC_CTA_SMEM=3, TC_CTA_GUARD=5)
    for src in (src2, src5): self.assertIn("ldmatrix", src)

  def test_small_weights_are_not_projections(self):
    # level 4+ paired reductions need a dense weight with both dims >= 1024
    stats, _ = render(swiglu(M=1024, K=512, N=512), self.ren, TC_CTA_SMEM=2, TC_CTA_GUARD=5)
    self.assertEqual(stats["declined"], 1)

if __name__ == '__main__':
  unittest.main()
