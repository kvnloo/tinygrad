import unittest
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.helpers import Context
from tinygrad.nn.splitkv import splitkv_decode, route_sdpa, auto_splits

def _ref(q, k, v, mask=None):
  B, Hq, _, D = q.shape
  k, v = np.repeat(k, Hq // k.shape[1], axis=1), np.repeat(v, Hq // v.shape[1], axis=1)
  s = (q.astype(np.float64) @ k.swapaxes(-1, -2)) / np.sqrt(D)
  if mask is not None: s = np.where(mask, s, -np.inf)
  m = s.max(-1, keepdims=True)
  p = np.where(np.isneginf(s), 0, np.exp(s - np.where(np.isneginf(m), 0, m)))
  l = p.sum(-1, keepdims=True)
  return np.where(l == 0, 0, (p @ v) / np.where(l == 0, 1, l))

class TestSplitKV(unittest.TestCase):
  def setUp(self):
    rng = np.random.default_rng(0)
    self.q, self.k, self.v = (rng.standard_normal(s).astype(np.float32) for s in [(2, 4, 1, 16), (2, 2, 100, 16), (2, 2, 100, 16)])

  def test_decode_gqa(self):
    for S in (1, 3, 7, 100, 128):
      out = splitkv_decode(Tensor(self.q), Tensor(self.k), Tensor(self.v), S).numpy()
      np.testing.assert_allclose(out, _ref(self.q, self.k, self.v), atol=1e-5, rtol=1e-5, err_msg=f"S={S}")

  def test_decode_mask(self):
    mask = np.ones((2, 4, 1, 100), dtype=bool)
    mask[0, :, :, 37:] = False
    mask[1, 1] = False  # an all-masked row is 0
    out = splitkv_decode(Tensor(self.q), Tensor(self.k), Tensor(self.v), 8, attn_mask=Tensor(mask)).numpy()
    np.testing.assert_allclose(out, _ref(self.q, self.k, self.v, mask), atol=1e-5, rtol=1e-5)
    np.testing.assert_equal(out[1, 1], 0)

  def test_route(self):
    q, k = Tensor.empty(1, 4, 1, 16), Tensor.empty(1, 4, 1024, 16)
    self.assertIsNotNone(route_sdpa(q, k, k))
    self.assertIsNone(route_sdpa(q, Tensor.empty(1, 4, 1023, 16), Tensor.empty(1, 4, 1023, 16)))
    self.assertIsNone(route_sdpa(Tensor.empty(1, 4, 2, 16), k, k))
    self.assertIsNone(route_sdpa(q, k, k, is_causal=True))
    self.assertIsNone(route_sdpa(q, Tensor.empty(1, 2, 1024, 16), Tensor.empty(1, 2, 1024, 16)))
    self.assertEqual([auto_splits(n) for n in (1024, 2048, 4096, 1 << 20)], [16, 32, 64, 64])

  def test_sdpa_matches_stock(self):
    rng = np.random.default_rng(1)
    q, k, v = (rng.standard_normal(s).astype(np.float32) for s in [(1, 4, 1, 32), (1, 2, 1500, 32), (1, 2, 1500, 32)])
    with Context(SPLITKV=0): stock = Tensor(q).scaled_dot_product_attention(Tensor(k), Tensor(v), enable_gqa=True).numpy()
    with Context(SPLITKV=1): split = Tensor(q).scaled_dot_product_attention(Tensor(k), Tensor(v), enable_gqa=True).numpy()
    np.testing.assert_allclose(split, stock, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(split, _ref(q, k, v), atol=1e-5, rtol=1e-5)

  def test_half(self):
    q, k, v = (Tensor(x).cast(dtypes.half) for x in (self.q, self.k, self.v))
    out = splitkv_decode(q, k, v, 4)
    self.assertEqual(out.dtype, dtypes.half)
    np.testing.assert_allclose(out.float().numpy(), _ref(*(x.float().numpy() for x in (q, k, v))), atol=2e-3, rtol=2e-3)

if __name__ == '__main__':
  unittest.main()
