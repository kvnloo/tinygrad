import unittest
from unittest import mock
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import UOp, Ops, sym_infer
from tinygrad.codegen import to_program
from tinygrad.codegen.late import cta_smem
from tinygrad.codegen.late.cta_smem import _swiz_params, _smem_elem_off, _can_hoist_ksub, cta_smem_supported
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.helpers import Target, Context, TC_CTA_SMEM

def cuda_renderer(arch:str) -> CUDARenderer:
  # render only, nvrtc is not needed to produce the source
  with mock.patch("tinygrad.runtime.support.compiler_cuda.NVRTCCompiler", **{"return_value.compile_cached.return_value": b""}):
    return CUDARenderer(Target("CUDA", arch=arch))

def render_gemm(ren, M=1024, N=1024, K=1024, i8=False, **ctx) -> str:
  if i8:  # int8 x int8 -> int32 with K-contiguous weights (x @ W.T), widened before the multiply so the product is exact
    a, b = Tensor.empty(M, K, dtype=dtypes.int8), Tensor.empty(N, K, dtype=dtypes.int8)
    out = a.cast(dtypes.int32) @ b.cast(dtypes.int32).T
  else: out = Tensor.empty(M, K, dtype=dtypes.half) @ Tensor.empty(K, N, dtype=dtypes.half)
  with Context(**ctx): prg = to_program(out.schedule_linear().src[-1].src[0], ren)
  return next(s.arg for s in prg.src if s.op is Ops.SOURCE)

def elem_off(H:int, W:int, swiz, vec:int=8):
  r, c = UOp.variable("r", 0, 4096, dtypes.int32), UOp.variable("c", 0, 4096, dtypes.int32)
  e = _smem_elem_off(r, c, H, W, 0, swiz, vec)
  return lambda rr, cc: sym_infer(e, {"r":rr, "c":cc})

class TestCTASmemSwizzle(unittest.TestCase):
  SHAPES = [(H, W) for H in (16, 32, 64) for W in (16, 32, 64)]

  def test_swizzle_off_or_unaligned_uses_padding(self):
    self.assertIsNone(_swiz_params(64, 64, 8, use_swizzle=False))
    self.assertIsNone(_swiz_params(1, 64, 8, use_swizzle=True))
    self.assertIsNone(_swiz_params(64, 8, 8, use_swizzle=True))
    self.assertIsNone(_swiz_params(64, 48, 8, use_swizzle=True))

  def test_swizzle_is_a_bijection(self):
    for H, W in self.SHAPES:
      off = elem_off(H, W, swiz:=_swiz_params(H, W, 8, True))
      self.assertIsNotNone(swiz)
      self.assertEqual({off(r, c) for r in range(H) for c in range(W)}, set(range(H*W)), (H, W))

  def test_ldmatrix_rows_are_bank_conflict_free(self):
    # one ldmatrix 8x8 phase reads the same 16B chunk of 8 consecutive rows: all 8 must land in distinct 16B bank groups
    for H, W in self.SHAPES:
      off = elem_off(H, W, _swiz_params(H, W, 8, True))
      for r0 in range(0, H, 8):
        for c0 in range(0, W, 8): self.assertEqual(len({(off(r0+i, c0)*2//16) % 8 for i in range(8)}), 8, (H, W, r0, c0))

  def test_hoisted_ksub_offset(self):
    # when _can_hoist_ksub allows it, the K sub-tile offset is applied once to the base offset (XOR on the column chunk, add on rows)
    cases = 0
    for H, W in self.SHAPES:
      swiz = _swiz_params(H, W, 8, True)
      off = elem_off(H, W, swiz)
      for step in (8, 16, 32):
        if step < W and _can_hoist_ksub(W, 8, swiz, "col", step):
          for r in range(H):
            for c in range(step):
              for j in range(W//step):
                self.assertEqual(off(r, c+j*step), off(r, c) ^ (j << (step.bit_length()-1)), (H, W, step, r, c, j))
                cases += 1
        if step < H and _can_hoist_ksub(W, 8, swiz, "row", step):
          for r in range(step):
            for c in range(W):
              for j in range(H//step):
                self.assertEqual(off(r+j*step, c), off(r, c) + j*step*W, (H, W, step, r, c, j))
                cases += 1
    self.assertGreater(cases, 40000)

  def test_hoist_rejected_without_power_of_two_chunks(self):
    swiz = _swiz_params(64, 64, 8, True)
    self.assertFalse(_can_hoist_ksub(64, 8, swiz, "col", 24))
    self.assertFalse(_can_hoist_ksub(64, 8, swiz, "row", 4))
    self.assertTrue(_can_hoist_ksub(64, 8, None, "col", 24))
    self.assertFalse(_can_hoist_ksub(64, 8, swiz, None, 16))

class TestCTASmemCodegen(unittest.TestCase):
  def test_defaults_off(self):
    self.assertEqual(TC_CTA_SMEM.value, 0)

  def test_supported_renderers(self):
    self.assertTrue(cta_smem_supported(cuda_renderer("sm_80")))
    self.assertTrue(cta_smem_supported(cuda_renderer("sm_89")))
    self.assertFalse(cta_smem_supported(cuda_renderer("sm_75")))
    # only the CUDA C renderer emits the inline asm, not other renderers that target the same arch
    self.assertFalse(cta_smem_supported(mock.Mock(target=Target("CUDA", arch="sm_80"))))

  def test_default_gemm_is_untouched(self):
    src = render_gemm(cuda_renderer("sm_80"))
    for s in ("ldmatrix", "cp.async", "__shared__"): self.assertNotIn(s, src)

  def test_o17_gemm_uses_ldmatrix_and_cp_async(self):
    src = render_gemm(cuda_renderer("sm_80"), TC_CTA_SMEM=3)
    for s in ("ldmatrix.sync.aligned.m8n8.x4", "cp.async.cg.shared.global", "cp.async.wait_group", "__shared__"): self.assertIn(s, src)
    self.assertTrue(cta_smem.LAST["engaged"])
    self.assertTrue(cta_smem.LAST["swizzle"])
    self.assertGreater(cta_smem.LAST["ldm_x4"], 0)

  def test_o17_without_ldmatrix_or_swizzle(self):
    src = render_gemm(cuda_renderer("sm_80"), TC_CTA_SMEM=3, TC_CTA_LDM=0, TC_CTA_SWIZZLE=0)
    self.assertNotIn("ldmatrix", src)
    self.assertIn("cp.async.cg.shared.global", src)
    self.assertFalse(cta_smem.LAST["swizzle"])

  def test_pre_sm80_is_untouched(self):
    src = render_gemm(cuda_renderer("sm_75"), TC_CTA_SMEM=3)
    for s in ("ldmatrix", "cp.async"): self.assertNotIn(s, src)

class TestCTASmemInt8(unittest.TestCase):
  MMA = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"

  def test_int8_swizzle_is_a_bijection(self):
    for H, W in [(H, W) for H in (16, 64, 128) for W in (32, 64, 128)]:
      off = elem_off(H, W, swiz:=_swiz_params(H, W, 16, True), 16)
      self.assertIsNotNone(swiz)
      self.assertEqual(sorted(off(r, c) for r in range(H) for c in range(W)), list(range(H * W)))

  def test_int8_tensor_core_from_registers(self):
    src = render_gemm(cuda_renderer("sm_80"), i8=True)
    self.assertIn(self.MMA, src)
    for s in ("ldmatrix", "cp.async"): self.assertNotIn(s, src)

  def test_int8_cta_smem_uses_ldmatrix_without_trans(self):
    for arch, (M, N, K) in [("sm_80", (1024, 1024, 1024)), ("sm_89", (2048, 14336, 4096)), ("sm_80", (512, 4096, 4096))]:
      src = render_gemm(cuda_renderer(arch), M, N, K, i8=True, TC_CTA_SMEM=3)
      for s in (self.MMA, "ldmatrix.sync.aligned.m8n8.x4.shared.b16", "cp.async.cg.shared.global", "struct __align__(8) signed_char8"):
        self.assertIn(s, src)
      self.assertNotIn("__ldm_x4_trans<", src)
      self.assertTrue(cta_smem.LAST["engaged"] and cta_smem.LAST["swizzle"])
      self.assertGreater(cta_smem.LAST["ldm_x4"], 0)

  def test_w8a8_linear_inside_function_no_cpu_realize(self):
    import os
    from tinygrad import function, getenv
    from tinygrad.llm.model import Linear
    lin = Linear(128, 128, bias=False)
    w = Tensor.empty(128, 128, dtype=dtypes.half).float()
    lin.qw_scale = (w.abs().max(1).maximum(1e-12) / 127).realize()
    lin.weight = (w / lin.qw_scale[:, None]).round().cast(dtypes.int8).realize()
    @function(allow_implicit=True)
    def fwd(x:Tensor) -> Tensor: return lin(x)
    x = Tensor.empty(1, 32, 128, dtype=dtypes.float32).realize()
    with mock.patch.dict(os.environ, {"LLM_Q8_W8A8": "1", "LLM_PREFILL_TC": "1"}):
      getenv.cache_clear()
      try: out = fwd(x)
      finally: getenv.cache_clear()
    self.assertEqual(out.dtype, dtypes.half)
    self.assertEqual(out.shape, (1, 32, 128))

if __name__ == '__main__':
  unittest.main()
