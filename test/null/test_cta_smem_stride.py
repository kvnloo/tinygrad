import unittest
from unittest import mock
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import Ops
from tinygrad import codegen
from tinygrad.codegen import to_program
from tinygrad.codegen.late import cta_smem
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.helpers import Target, Context

def cuda_renderer(arch:str) -> CUDARenderer:
  # render only, nvrtc is not needed to produce the source
  with mock.patch("tinygrad.runtime.support.compiler_cuda.NVRTCCompiler", **{"return_value.compile_cached.return_value": b""}):
    return CUDARenderer(Target("CUDA", arch=arch))

def render(out:Tensor, **ctx) -> tuple[list[tuple[dict, dict]], str]:
  # capture every (plan_map, matched) pair the ldmatrix fragment matcher sees while rendering out
  calls:list[tuple[dict, dict]] = []
  real = cta_smem._match_ldm_fragments
  def spy(wmmas, plan_map, *args):
    calls.append((dict(plan_map), ret:=real(wmmas, plan_map, *args)))
    return ret
  ast = out.schedule_linear().src[-1].src[0]
  # an empty program cache: a kernel rendered earlier in the session would skip the matcher
  with mock.patch.object(cta_smem, "_match_ldm_fragments", spy), mock.patch.dict(codegen.to_program_cache, clear=True), Context(**ctx):
    src = next(s.arg for s in to_program(ast, cuda_renderer("sm_80")).src if s.op is Ops.SOURCE)
  return calls, src

def h(*shape) -> Tensor: return Tensor.empty(*shape, dtype=dtypes.half)

class TestCTASmemRowStride(unittest.TestCase):
  # each staged operand must be matched against its own global row pitch, never the last operand's
  def check(self, out:Tensor, **ctx) -> list[tuple[dict, dict]]:
    calls, src = render(out, TC_CTA_SMEM=3, **ctx)
    self.assertTrue(cta_smem.LAST["engaged"], cta_smem.LAST.get("reason"))
    own_r = {t["slot"]: t["R"] for t in cta_smem.LAST["tiles"]}
    self.assertEqual(len(calls), 1)
    plan_map, matched = calls[0]
    self.assertEqual(len(plan_map), 2)
    for p, (_, _, _, R) in plan_map.items(): self.assertEqual(R, own_r[p.arg.slot], p.arg.slot)
    # both operands' fragments are matched, so neither falls back to scalar shared loads
    self.assertEqual({info["p"] for info in matched.values()}, set(plan_map))
    self.assertIn("ldmatrix", src)
    return calls

  def test_unequal_pitches(self):
    for M, N, K in ((1024, 2048, 1024), (1024, 1024, 2048), (512, 3072, 1024), (2048, 512, 4096)):
      with self.subTest(M=M, N=N, K=K):
        (plan_map, _), = self.check(h(M, K) @ h(K, N))
        self.assertEqual(len({R for *_, R in plan_map.values()}), 2, "pitches differ so the bound strides must differ")

  def test_transposed_weight(self):
    # x @ w.T with w (N, K): both operands are K-contiguous, the B fragments come from the transposed ldmatrix path
    self.check(h(1024, 1024) @ h(2048, 1024).T)

  def test_offset_views_decline(self):
    # column and row slices give nonzero base offsets and pitches larger than the logical extent: cta_gemm_eligible declines them,
    # so they render the stock tensor core kernel without staging
    for out in (h(1024, 1152)[:, 128:] @ h(1024, 2048), h(1024, 1024) @ h(1088, 2048)[64:]):
      cta_smem.LAST.clear()
      calls, src = render(out, TC_CTA_SMEM=3)
      self.assertEqual((calls, cta_smem.LAST), ([], {}))
      self.assertNotIn("ldmatrix", src)
      self.assertIn("mma", src)

  def test_staging_wrap(self):
    for stages, kgroup in ((2, 1), (4, 1), (2, 2)):
      with self.subTest(stages=stages, kgroup=kgroup):
        self.check(h(1024, 4096) @ h(4096, 2048), TC_CTA_STAGES=stages, TC_CTA_KGROUP=kgroup)

  def test_tail_declines(self):
    # tiles that do not divide the problem are declined and render exactly like the stock kernel
    for M, N, K in ((1000, 1024, 1024), (1024, 1000, 1024)):
      with self.subTest(M=M, N=N, K=K):
        calls, src = render(h(M, K) @ h(K, N), TC_CTA_SMEM=3)
        self.assertFalse(calls)
        self.assertNotIn("ldmatrix", src)

if __name__ == '__main__':
  unittest.main()
