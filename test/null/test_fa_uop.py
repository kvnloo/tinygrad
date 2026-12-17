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
    if prefix == "r_0fafwd": self.assertIn("__shfl_xor_sync", src)  # warp reduce of the online softmax max/sum

  def test_pick_tc_and_geometry(self):
    self.assertEqual((self.tc.dtype_in, self.tc.dtype_out), (dtypes.half, dtypes.float))
    g = Geo(self.tc, D, W=4, BK=32)
    self.assertEqual((g.BQ, g.NT), (64, 128))
    with self.assertRaises(RuntimeError): pick_tc(cuda_renderer("sm_75"), dtypes.bfloat16)

  def test_forward(self):
    g = Geo(self.tc, D, W=self.cfg["w_fwd"], BK=self.cfg["bk_fwd"])
    o, lse = Tensor.custom_kernel(t(B, H, L, D), t(B, H, L, dtype=dtypes.float), self.q, self.k, self.v,
                                  fxn=fa_v2_fwd_kernel(g, B, H, HKV, L, True, self.ren, q_smem=self.cfg["q_smem"]))[:2]
    self.check(*render(o, self.ren), "r_0fafwd")

  def test_dq(self):
    g = Geo(self.tc, D, W=self.cfg["w_dq"], BK=self.cfg["bk_dq"])
    dq = Tensor.custom_kernel(t(B, H, L, D), self.do, self.q, self.k, self.v, self.lse, self.delta,
                              fxn=fa_v2_dq_kernel(g, B, H, HKV, L, True, self.ren, q_smem=self.cfg["q_smem"]))[0]
    self.check(*render(dq, self.ren), "r_0fadq")

  def test_fused_dkv(self):
    g = Geo(self.tc, D, W=self.cfg["w_dkv"], BK=self.cfg["bc_dkv"])
    dk, _ = Tensor.custom_kernel(t(B, HKV, L, D), t(B, HKV, L, D), self.do, self.q, self.k, self.v, self.lse, self.delta,
                                 fxn=fa_v2_dkv_kernel(g, B, H, HKV, L, True, self.ren, kv_smem=self.cfg["kv_smem"]))[:2]
    self.check(*render(dk, self.ren), "r_0fadkv")

  def test_split_dk_dv_with_smem(self):
    g = Geo(self.tc, D, W=2, BK=16)
    dv = Tensor.custom_kernel(t(B, HKV, L, D), self.do, self.q, self.k, self.lse, fxn=fa_v2_dv_kernel(g, B, H, HKV, L, False, self.ren))[0]
    dk = Tensor.custom_kernel(t(B, HKV, L, D), self.do, self.q, self.k, self.v, self.lse, self.delta,
                              fxn=fa_v2_dk_kernel(g, B, H, HKV, L, False, self.ren))[0]
    for out, prefix in ((dv, "r_0fadv"), (dk, "r_0fadk")):
      name, src = render(out, self.ren)
      self.check(name, src, prefix)
      self.assertIn("__shared__", src)

  def test_fused_adamw_sm80_codegen(self):
    from extra.fa_uop.fused_adamw import make_adamw_kernel
    n = 4096
    p, m, v, g = (t(n, dtype=dtypes.bfloat16) for _ in range(4))
    b1t, b2t, lr = t(1, dtype=dtypes.float), t(1, dtype=dtypes.float), t(1, dtype=dtypes.float)
    out = Tensor.custom_kernel(p, m, v, g, b1t, b2t, lr, fxn=make_adamw_kernel(n, 0.9, 0.95, 1e-8, 0.1, True))[0]
    name, src = render(out, self.ren)
    self.assertEqual(name, f"r_0adamw_{n}")
    self.assertIn("__launch_bounds__(128)", src)
    self.assertIn("nv_bfloat164", src)

  def test_fused_adamw_cpu_parity(self):
    import numpy as np
    from tinygrad import Context, TinyJit
    from tinygrad.nn.optim import AdamW
    rng = np.random.default_rng(7)
    w0 = rng.standard_normal((16, 64)).astype(np.float32) * 0.1
    x0 = rng.standard_normal((8, 16)).astype(np.float32) * 0.5
    def run(fused: int):
      p = Tensor(w0, device="CPU").cast(dtypes.bfloat16).contiguous().realize()
      tx = Tensor(x0, device="CPU").cast(dtypes.bfloat16).contiguous().realize()
      opt = AdamW([p], lr=1e-2, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.1)
      @TinyJit
      def step(x):
        with Context(TRAINING=1, FUSE_ADAMW=fused):
          opt.zero_grad()
          loss = (x @ p).float().square().mean()
          loss.backward()
          Tensor.realize(loss, *opt.schedule_step())
        return loss
      return [float(step(tx).item()) for _ in range(5)], p.float().numpy()
    l_ref, w_ref = run(0)
    l_fus, w_fus = run(1)
    self.assertLess(max(abs(a - b) for a, b in zip(l_ref, l_fus)), 1e-4)
    self.assertLess(float(np.max(np.abs(w_ref - w_fus))), 5e-3)

if __name__ == '__main__':
  unittest.main()
