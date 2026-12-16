# Row pitch is bound per staged operand: two operands of one GEMM can have different pitches, layouts and base offsets.
# Shapes the pipeline can not tile exactly (tails, misaligned rows, fp32) must decline and render the TC_CTA_SMEM=0 kernel.
import unittest
from tinygrad import Tensor, dtypes
from tinygrad.helpers import Context
from tinygrad.codegen.late import cta_smem
from test.null.test_cta_smem_composed import cuda_renderer, render

def gemm(M=512, K=1024, N=2048, a_pitch=None, a_off=0, a_rows_off=0, a_t=False, b_kn=False, dtype=dtypes.half) -> Tensor:
  if a_t: a = Tensor.empty(K, M, dtype=dtype).T
  else: a = Tensor.empty(M + a_rows_off, a_pitch or K, dtype=dtype)[a_rows_off:, a_off:a_off+K]
  b = Tensor.empty(K, N, dtype=dtype) if b_kn else Tensor.empty(N, K, dtype=dtype).T
  return a @ b

class TestCTASmemStride(unittest.TestCase):
  def setUp(self): self.ren = cuda_renderer("sm_80")

  def staged(self, out:Tensor, mode:int) -> tuple[list[tuple[int, list[int]]], str]:
    stats, src = render(out, self.ren, TC_CTA_SMEM=mode, TC_CTA_GUARD=5)
    self.assertEqual((stats["eligible"], stats["fallback"]), (1, 0))
    self.assertTrue(cta_smem.LAST["engaged"])
    return sorted((t["R"], t["coef"]) for t in cta_smem.LAST["tiles"]), src

  def test_unequal_pitches(self):
    for dtype in (dtypes.half, dtypes.bfloat16):
      for mode in (2, 3):
        with self.subTest(dtype=dtype, mode=mode):
          tiles, src = self.staged(gemm(a_pitch=1152, a_off=64, dtype=dtype), mode)
          # x rows are 1152 apart, w rows 1024: each tile's CTA step is its own block height times its own pitch
          self.assertEqual([R for R, _ in tiles], [1024, 1152])
          for R, coef in tiles:
            (cta_step,) = [c for c in coef[:-1] if c]
            self.assertEqual(cta_step % R, 0)
            self.assertIn(cta_step // R, (64, 128))
          self.assertNotEqual(src, self.staged(gemm(), mode)[1])

  def test_unequal_pitches_keep_every_ldmatrix(self):
    # with one pitch for both operands the x fragments stop matching their lane pattern and fall back to scalar shared loads
    self.staged(gemm(), 3)
    contiguous = (cta_smem.LAST["ldm_x4"], cta_smem.LAST["ldm_x2"])
    for kw in (dict(a_pitch=1152, a_off=64), dict(a_t=True), dict(b_kn=True), dict(a_t=True, b_kn=True)):
      with self.subTest(**kw):
        self.staged(gemm(**kw), 3)
        self.assertEqual((cta_smem.LAST["ldm_x4"], cta_smem.LAST["ldm_x2"]), contiguous)

  def test_transposed_operands(self):
    for mode in (2, 3):
      with self.subTest(mode=mode):
        self.assertEqual([R for R, _ in self.staged(gemm(a_t=True), mode)[0]], [512, 1024])
        self.assertEqual([R for R, _ in self.staged(gemm(b_kn=True), mode)[0]], [1024, 2048])

  def test_nonzero_row_offset(self):
    for mode in (2, 3):
      with self.subTest(mode=mode):
        tiles, src = self.staged(gemm(a_rows_off=64), mode)
        base_tiles, base_src = self.staged(gemm(), mode)
        self.assertEqual(tiles, base_tiles)
        self.assertNotEqual(src, base_src)

  def test_short_k_ring_wraps(self):
    # K=64: 4 MMA steps grouped by 2 into 2 blocks, a 2 stage ring that wraps once per tile
    self.staged(gemm(K=64), 3)
    self.assertEqual((cta_smem.LAST["kgroup"], cta_smem.LAST["stages"]), (2, 2))
    self.staged(gemm(K=128), 3)
    self.assertEqual((cta_smem.LAST["kgroup"], cta_smem.LAST["stages"]), (4, 2))

  def test_three_stage_ring(self):
    # TC_CTA_STAGES=3: the ring slot of a K block is a modulo, and each block waits with one copy still in flight
    with Context(TC_CTA_STAGES=3): src = self.staged(gemm(), 3)[1]
    self.assertEqual(cta_smem.LAST["stages"], 3)
    self.assertIn("cp.async.wait_group 1;", src)
    self.assertNotIn("cp.async.wait_group 2;", src)

  def test_declines_render_the_unstaged_kernel(self):
    cases = {"misaligned_pitch": lambda: gemm(a_pitch=1028), "misaligned_offset": lambda: gemm(a_pitch=1028, a_off=4),
             "tail_m": lambda: gemm(M=1000), "tail_n": lambda: gemm(N=2000), "tail_k": lambda: gemm(K=1000),
             "float32": lambda: gemm(dtype=dtypes.float32),
             "b_pitch": lambda: Tensor.empty(512, 1024, dtype=dtypes.half) @ Tensor.empty(2048, 1280, dtype=dtypes.half)[:, 128:1152].T}
    for name, out in cases.items():
      off = render(out(), self.ren)[1]
      for mode in (2, 3):
        with self.subTest(name=name, mode=mode):
          cta_smem.LAST.clear()
          stats, src = render(out(), self.ren, TC_CTA_SMEM=mode, TC_CTA_GUARD=5)
          self.assertFalse(cta_smem.LAST.get("engaged", False))
          self.assertGreater(stats["fallback"] + stats["declined"], 0)
          self.assertEqual(src, off)

  def test_head_major_projection_store(self):
    # the attention v projection stores [M, H*hd] head-major: three output ranges, N split into (head, d)
    def proj(): return gemm(N=1024).reshape(512, 8, 128).transpose(0, 1).contiguous()
    off = render(proj(), self.ren)[1]
    for mode in (2, 3):
      with self.subTest(mode=mode):
        self.assertEqual([R for R, _ in self.staged(proj(), mode)[0]], [1024, 1024])
        cta_smem.LAST.clear()
        stats, src = render(proj(), self.ren, TC_CTA_SMEM=mode, TC_CTA_GUARD=2)
        self.assertFalse(cta_smem.LAST.get("engaged", False))
        self.assertEqual(src, off)

  def test_batched_gemm_over_heads_declines(self):
    # attention P@V shares the head range between both operands: a batched GEMM, not a projection with a split N
    def pv(): return Tensor.empty(8, 1024, 1024, dtype=dtypes.half) @ Tensor.empty(8, 1024, 128, dtype=dtypes.half)
    off = render(pv(), self.ren)[1]
    for mode in (2, 3):
      with self.subTest(mode=mode):
        cta_smem.LAST.clear()
        stats, src = render(pv(), self.ren, TC_CTA_SMEM=mode, TC_CTA_GUARD=5)
        self.assertFalse(cta_smem.LAST.get("engaged", False))
        self.assertEqual(src, off)

if __name__ == "__main__":
  unittest.main()
