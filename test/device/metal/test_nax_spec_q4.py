import unittest
import numpy as np
from tinygrad import Tensor, Device, dtypes
from tinygrad.renderer.metal_nax import nax_supported, nax_spec_sdpa
from tinygrad.renderer.metal_q4 import q4_0_quantize, q4_0_dequantize, q4_0_gemv

@unittest.skipUnless(nax_supported(Device.DEFAULT), "needs Apple10+ neural accelerators")
class TestSpecVerifyAttention(unittest.TestCase):
  def _ref(self, q, k, v):
    q, k, v = (a.astype(np.float64) for a in (q, k, v))
    hq, lq, d = q.shape[1:]; hkv, lk = k.shape[1], k.shape[2]
    out = np.zeros_like(q)
    for h in range(hq):
      s = q[0, h] @ k[0, h // (hq // hkv)].T / np.sqrt(d)
      for i in range(lq): s[i, lk - lq + i + 1:] = -np.inf
      p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
      out[0, h] = p @ v[0, h // (hq // hkv)]
    return out

  def test_bottom_right_causal_gqa(self):
    rng = np.random.default_rng(0)
    for lq in (1, 2, 4, 7):
      for lk in (lq, 33, 1000):
        with self.subTest(lq=lq, lk=lk):
          q = rng.standard_normal((1, 8, lq, 64)).astype(np.float16)
          k, v = (rng.standard_normal((1, 2, lk, 64)).astype(np.float16) for _ in range(2))
          out = nax_spec_sdpa(Tensor(q), Tensor(k), Tensor(v)).float().numpy()
          np.testing.assert_allclose(out, self._ref(q, k, v), atol=2e-3, rtol=0)

  def test_last_row_equals_one_token_decode(self):
    # row i of a 4-position verify must equal decoding that position alone against its own prefix
    rng = np.random.default_rng(1)
    q = rng.standard_normal((1, 8, 4, 64)).astype(np.float16)
    k, v = (rng.standard_normal((1, 2, 200, 64)).astype(np.float16) for _ in range(2))
    full = nax_spec_sdpa(Tensor(q), Tensor(k), Tensor(v)).float().numpy()
    for i in range(4):
      one = nax_spec_sdpa(Tensor(q[:, :, i:i+1]), Tensor(k[:, :, :197 + i]), Tensor(v[:, :, :197 + i])).float().numpy()
      np.testing.assert_allclose(full[:, :, i:i+1], one, atol=1e-3, rtol=0)

@unittest.skipUnless(Device.DEFAULT == "METAL", "Metal only")
class TestQ4Gemv(unittest.TestCase):
  def test_matches_dequantized_reference(self):
    rng = np.random.default_rng(2)
    for n, k, lq in ((64, 128, 1), (100, 256, 3), (257, 4096, 4)):
      with self.subTest(n=n, k=k, lq=lq):
        w = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
        pk = q4_0_quantize(w)
        x = rng.standard_normal((lq, k)).astype(np.float16)
        y = q4_0_gemv(Tensor(x), Tensor(pk.reshape(-1)), n).float().numpy()
        ref = x.astype(np.float32) @ q4_0_dequantize(pk).T
        np.testing.assert_allclose(y / np.abs(ref).max(), ref / np.abs(ref).max(), atol=2e-3, rtol=0)

  def test_roundtrip_error_bounded(self):
    w = np.random.default_rng(3).standard_normal((8, 128)).astype(np.float32)
    err = np.abs(q4_0_dequantize(q4_0_quantize(w)) - w).max()
    self.assertLess(err, 0.6)  # about one quantization step (amax/8) for N(0,1) data

if __name__ == "__main__": unittest.main()
