import unittest
from unittest import mock
from tinygrad import Tensor, dtypes
from tinygrad.codegen.opt.cost_model import gpu_model, occupancy, flat_block_candidates, wave_fill, gemm_tile_score
from tinygrad.codegen.opt.heuristic import hand_coded_optimizations
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.helpers import Target, Context
from tinygrad.uop.ops import AxisType

def cuda(arch:str) -> CUDARenderer:
  with mock.patch("tinygrad.runtime.support.compiler_cuda.NVRTCCompiler", **{"return_value.compile_cached.return_value": b""}):
    return CUDARenderer(Target("CUDA", arch=arch))

def locals_of(t:Tensor, ren) -> list[int]:
  k = hand_coded_optimizations(Scheduler(t.schedule_linear().src[-1].src[0], ren))
  return [int(k.full_shape[a]) for a in k.axes_of(AxisType.LOCAL)]

class TestOccupancy(unittest.TestCase):
  def test_32_thread_blocks_cap_a100_at_half(self):
    m = gpu_model("sm_80")
    self.assertEqual(occupancy(m, 32), 0.5)
    self.assertEqual(occupancy(m, 64), 1.0)
    self.assertEqual(occupancy(m, 128), 1.0)

  def test_ranking_matches_the_O35D_hand_set_128_then_64(self):
    for arch in ("sm_80", "sm_86", "sm_89", "sm_90"): self.assertEqual(flat_block_candidates(gpu_model(arch)), [128, 64], arch)

  def test_unknown_arch_has_no_opinion(self):
    self.assertIsNone(gpu_model("gfx1100"))
    self.assertIsNone(gpu_model("sm_61"))
    self.assertEqual(flat_block_candidates(None), [])

  def test_wave_fill_and_tile_score_bounds(self):
    m = gpu_model("sm_80")
    self.assertEqual(wave_fill(216, m, 1), 1.0)
    self.assertAlmostEqual(wave_fill(108*3//2, m, 1), 0.75)
    for bm, bn in ((128, 128), (128, 64), (64, 64)): self.assertGreater(gemm_tile_score(4096, 4096, bm, bn, m, 2), 0)

  def test_big_square_gemm_prefers_128x128_small_prefers_smaller(self):
    m = gpu_model("sm_80")
    def sc(M, N): return max(((128, 128), (128, 64), (64, 64)), key=lambda t: gemm_tile_score(M, N, *t, m, 2))
    self.assertEqual(sc(8192, 8192), (128, 128))
    self.assertEqual(sc(512, 512), (64, 64))

class TestFlatElementwise(unittest.TestCase):
  """zero flags: the flat elementwise block is picked from the arch model at the default TC_CTA_GUARD, equal to the old guard>=11 choice"""
  def flat_local(self, n:int, arch:str, guard:int|None=None):
    ren = cuda(arch)
    t = (Tensor.empty(n, dtype=dtypes.float32) * 2 + 1)
    kw = {} if guard is None else {"TC_CTA_GUARD": guard}
    with Context(**kw): return locals_of(t, ren)

  def test_default_equals_old_guard_11(self):
    # the 128-thread block the removed TC_CTA_GUARD>=11 gate chose (390-kernel sweep, 5 archs: 0 differences, see report)
    for n in (1 << 20, 1 << 24, 3 * 1 << 22, 96 * 1024):
      for arch in ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90"): self.assertEqual(self.flat_local(n, arch), [128], (n, arch))

  def test_128_threads_on_flat(self):
    self.assertEqual(self.flat_local(1 << 22, "sm_80"), [128])

  def test_indivisible_falls_back_to_the_generic_ladder(self):
    self.assertEqual(self.flat_local(96*1024, "sm_80"), [128])
    self.assertEqual(self.flat_local(32*3*1001, "sm_80"), [32])  # 96096 % 128, % 64 != 0

  def test_unknown_arch_unchanged(self):
    self.assertEqual(self.flat_local(1 << 22, "sm_61"), [32])

if __name__ == "__main__": unittest.main()
