import unittest
from unittest import mock
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import Ops
from tinygrad.helpers import Target
from tinygrad.codegen import to_program
from tinygrad.renderer.cstyle import CUDARenderer
from extra.fa_uop.flash_attention_v2 import Geo, default_cfg, pick_tc, fa_v2_fwd_kernel, fa_v2_dq_kernel, fa_v2_dkv_kernel, fa_v2_dv_kernel, \
  fa_v2_dk_kernel

def cuda_renderer(arch:str) -> CUDARenderer:
  # render only, nvrtc is not needed to produce the source
  with mock.patch("tinygrad.runtime.support.compiler_cuda.NVRTCCompiler", **{"return_value.compile_cached.return_value": b""}):
    return CUDARenderer(Target("CUDA", arch=arch))

B, H, HKV, L, D = 1, 4, 2, 128, 64

def t(*shape, dtype=dtypes.half) -> Tensor: return Tensor.empty(*shape, dtype=dtype, device="NULL")

def render(out:Tensor, ren) -> tuple[str, str]:
  sink = out.schedule_linear().src[-1].src[0]
  assert sink.op is Ops.SINK
  return sink.arg.name, next(s.arg for s in to_program(sink, ren).src if s.op is Ops.SOURCE)

# the kernels are written in UOps, rendering them for sm_80 needs no GPU
class TestFlashAttentionUOp(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.ren = cuda_renderer("sm_80")
    cls.tc = pick_tc(cls.ren, dtypes.half)
    cls.cfg = default_cfg("CUDA", D)
    cls.q, cls.k, cls.v, cls.do = t(B, H, L, D), t(B, HKV, L, D), t(B, HKV, L, D), t(B, H, L, D)
    cls.lse, cls.delta = t(B, H, L, dtype=dtypes.float), t(B, H, L, dtype=dtypes.float)

  def check(self, name:str, src:str, prefix:str):
    self.assertTrue(name.startswith(prefix), name)
    self.assertIn("mma.sync", src)
    if prefix == "fa_v2_fwd": self.assertIn("__shfl_xor_sync", src)  # warp reduce of the online softmax max/sum

  def test_pick_tc_and_geometry(self):
    self.assertEqual((self.tc.dtype_in, self.tc.dtype_out), (dtypes.half, dtypes.float))
    g = Geo(self.tc, D, W=4, BK=32)
    self.assertEqual((g.BQ, g.NT), (64, 128))
    with self.assertRaises(RuntimeError): pick_tc(cuda_renderer("sm_75"), dtypes.bfloat16)

  def test_forward(self):
    g = Geo(self.tc, D, W=self.cfg["w_fwd"], BK=self.cfg["bk_fwd"])
    o, lse = Tensor.custom_kernel(t(B, H, L, D), t(B, H, L, dtype=dtypes.float), self.q, self.k, self.v,
                                  fxn=fa_v2_fwd_kernel(g, B, H, HKV, L, True, self.ren, q_smem=self.cfg["q_smem"]))[:2]
    self.check(*render(o, self.ren), "fa_v2_fwd")

  def test_dq(self):
    g = Geo(self.tc, D, W=self.cfg["w_dq"], BK=self.cfg["bk_dq"])
    dq = Tensor.custom_kernel(t(B, H, L, D), self.do, self.q, self.k, self.v, self.lse, self.delta,
                              fxn=fa_v2_dq_kernel(g, B, H, HKV, L, True, self.ren, q_smem=self.cfg["q_smem"]))[0]
    self.check(*render(dq, self.ren), "fa_v2_dq")

  def test_fused_dkv(self):
    g = Geo(self.tc, D, W=self.cfg["w_dkv"], BK=self.cfg["bc_dkv"])
    dk, _ = Tensor.custom_kernel(t(B, HKV, L, D), t(B, HKV, L, D), self.do, self.q, self.k, self.v, self.lse, self.delta,
                                 fxn=fa_v2_dkv_kernel(g, B, H, HKV, L, True, self.ren, kv_smem=self.cfg["kv_smem"]))[:2]
    self.check(*render(dk, self.ren), "fa_v2_dkv")

  def test_split_dk_dv_with_smem(self):
    g = Geo(self.tc, D, W=2, BK=16)
    dv = Tensor.custom_kernel(t(B, HKV, L, D), self.do, self.q, self.k, self.lse, fxn=fa_v2_dv_kernel(g, B, H, HKV, L, False, self.ren))[0]
    dk = Tensor.custom_kernel(t(B, HKV, L, D), self.do, self.q, self.k, self.v, self.lse, self.delta,
                              fxn=fa_v2_dk_kernel(g, B, H, HKV, L, False, self.ren))[0]
    for out, prefix in ((dv, "fa_v2_dv"), (dk, "fa_v2_dk")):
      name, src = render(out, self.ren)
      self.check(name, src, prefix)
      self.assertIn("__shared__", src)

if __name__ == '__main__':
  unittest.main()
