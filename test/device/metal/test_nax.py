import unittest
import numpy as np
from tinygrad import Tensor, Device, dtypes, TinyJit
from tinygrad.helpers import Context
from tinygrad.renderer.metal_nax import nax_supported

def _np(t:Tensor) -> np.ndarray: return t.float().numpy().astype(np.float64)
def _T(x:np.ndarray) -> np.ndarray: return np.swapaxes(x, -1, -2)
def _nax_kernels(t:Tensor) -> list[str]:
  names = [getattr(call.src[0].arg, "name", "") for call in t.schedule_linear().src]
  return [n for n in names if isinstance(n, str) and n.startswith("nax_")]

@unittest.skipUnless(nax_supported(Device.DEFAULT), "needs Apple10+ neural accelerators")
class TestNAXMatmul(unittest.TestCase):
  def _close(self, out:Tensor, ref:np.ndarray, dt):
    o = _np(out)
    self.assertEqual(o.shape, ref.shape)
    tol = 2e-2 if dt == dtypes.bfloat16 else 3e-3
    np.testing.assert_allclose(o / max(np.abs(ref).max(), 1e-6), ref / max(np.abs(ref).max(), 1e-6), atol=tol, rtol=0)

  def test_shapes(self):
    for dt in (dtypes.half, dtypes.bfloat16):
      with self.subTest(dt=dt):
        a, b = Tensor.randn(96, 64, dtype=dt).realize(), Tensor.randn(80, 96, dtype=dt).realize()
        a2, b2 = Tensor.randn(64, 96, dtype=dt).realize(), Tensor.randn(96, 80, dtype=dt).realize()
        self._close(a.T @ b.T, _np(a).T @ _np(b).T, dt)
        self._close(a2 @ b.T, _np(a2) @ _np(b).T, dt)
        self._close(a.T @ b2, _np(a).T @ _np(b2), dt)
        x, y = Tensor.randn(2, 3, 33, 40, dtype=dt).realize(), Tensor.randn(2, 3, 40, 17, dtype=dt).realize()
        self._close(x @ y, _np(x) @ _np(y), dt)
        xf, w = Tensor.randn(2, 5, 40, dtype=dt).realize(), Tensor.randn(40, 70, dtype=dt).realize()
        self._close(xf @ w, _np(xf) @ _np(w), dt)
        xb = Tensor.randn(4, 33, 40, dtype=dt).realize()
        self._close(xb @ xb.transpose(-1, -2), _np(xb) @ _T(_np(xb)), dt)

  def test_ragged(self):
    a, b = Tensor.randn(129, 257, dtype=dtypes.half).realize(), Tensor.randn(257, 131, dtype=dtypes.half).realize()
    self._close(a @ b, _np(a) @ _np(b), dtypes.half)

  def test_float_out(self):
    a, b = Tensor.randn(64, 96, dtype=dtypes.half).realize(), Tensor.randn(96, 80, dtype=dtypes.half).realize()
    r = a.dot(b, dtype=dtypes.float)
    self.assertEqual(r.dtype, dtypes.float)
    self._close(r, _np(a) @ _np(b), dtypes.half)

  def test_uses_nax(self):
    a, b = Tensor.randn(64, 96, dtype=dtypes.half).realize(), Tensor.randn(96, 80, dtype=dtypes.half).realize()
    self.assertTrue(_nax_kernels(a @ b))
    with Context(NAX=0): self.assertFalse(_nax_kernels(a @ b))
    # matvec and float matmuls stay on the generic path
    self.assertFalse(_nax_kernels(Tensor.randn(1, 96, dtype=dtypes.half) @ b))
    self.assertFalse(_nax_kernels(Tensor.randn(64, 96) @ Tensor.randn(96, 80)))

  def test_grad(self):
    for dt in (dtypes.half, dtypes.bfloat16):
      for transposed in (False, True):
        with self.subTest(dt=dt, transposed=transposed):
          p = Tensor.randn(*((50, 37) if transposed else (37, 50)), dtype=dt).realize()
          q = Tensor.randn(*((29, 50) if transposed else (50, 29)), dtype=dt).realize()
          ((p.T @ q.T) if transposed else (p @ q)).float().square().sum().backward()
          P, Q = (_np(p).T, _np(q).T) if transposed else (_np(p), _np(q))
          G = 2 * (P @ Q)
          dP, dQ = G @ Q.T, P.T @ G
          if transposed: dP, dQ = dP.T, dQ.T
          self._close(p.grad, dP, dt if dt == dtypes.bfloat16 else dtypes.bfloat16)
          self._close(q.grad, dQ, dt if dt == dtypes.bfloat16 else dtypes.bfloat16)

  def test_jit(self):
    a, b = Tensor.randn(129, 257, dtype=dtypes.half).realize(), Tensor.randn(257, 131, dtype=dtypes.half).realize()
    @TinyJit
    def f(a, b): return (a @ b).realize()
    for _ in range(4):
      a.assign(Tensor.randn(129, 257, dtype=dtypes.half)).realize()
      self._close(f(a, b), _np(a) @ _np(b), dtypes.half)

  def test_int8(self):
    # int8 x int8 -> int32 is exact, the int32 accumulator cannot overflow here
    rng = np.random.default_rng(0)
    for (M, N, K) in ((37, 150, 200), (130, 96, 512), (3, 5, 7), (16, 64, 16), (257, 129, 1031)):
      with self.subTest(shape=(M, N, K)):
        a, b = rng.integers(-128, 128, (M, K)).astype(np.int8), rng.integers(-128, 128, (K, N)).astype(np.int8)
        ta, tb = Tensor(a).realize(), Tensor(b).realize()
        out = ta.matmul(tb, dtype=dtypes.int32)
        self.assertEqual(out.dtype, dtypes.int32)
        self.assertTrue(_nax_kernels(ta.matmul(tb, dtype=dtypes.int32)))  # scheduling consumes its tensor, so use a fresh one
        np.testing.assert_array_equal(out.numpy(), a.astype(np.int64) @ b.astype(np.int64))
    # batched and transposed operands
    a, b = rng.integers(-128, 128, (2, 40, 64)).astype(np.int8), rng.integers(-128, 128, (2, 48, 64)).astype(np.int8)
    np.testing.assert_array_equal(Tensor(a).matmul(Tensor(b).transpose(-1, -2), dtype=dtypes.int32).numpy(),
                                  a.astype(np.int64) @ np.swapaxes(b, -1, -2).astype(np.int64))
    # an int8 result type (which would wrap) and the NAX=0 path are the generic one
    self.assertFalse(_nax_kernels(Tensor(a[0]).matmul(Tensor(b[0]).T)))
    with Context(NAX=0):
      self.assertFalse(_nax_kernels(Tensor(a[0]).matmul(Tensor(b[0]).T, dtype=dtypes.int32)))
      np.testing.assert_array_equal(Tensor(a[0]).matmul(Tensor(b[0]).T, dtype=dtypes.int32).numpy(), a[0].astype(np.int64) @ b[0].astype(np.int64).T)

@unittest.skipUnless(nax_supported(Device.DEFAULT), "needs Apple10+ neural accelerators")
class TestNAXSDPA(unittest.TestCase):
  @staticmethod
  def _ref(q, k, v, causal=False):
    # float64 numpy softmax(q k^T / sqrt(d)) v, k and v already expanded to q's head count
    s = q @ _T(k) / np.sqrt(q.shape[-1])
    if causal: s = np.where(np.tril(np.ones(s.shape[-2:], dtype=bool)), s, -np.inf)
    s = np.exp(s - s.max(-1, keepdims=True))
    return (s / s.sum(-1, keepdims=True)) @ v

  def _check(self, B, H, HK, LQ, LK, D, DV, dt, causal):
    q, k, v = (Tensor.randn(B, h, L, d, dtype=dt).realize() for h, L, d in ((H, LQ, D), (HK, LK, D), (HK, LK, DV)))
    out = q.scaled_dot_product_attention(k, v, is_causal=causal, enable_gqa=H != HK)
    self.assertEqual(out.dtype, dt)
    kn, vn = (np.repeat(_np(t), H // HK, axis=1) for t in (k, v))
    ref = self._ref(_np(q), kn, vn, causal)
    np.testing.assert_allclose(_np(out), ref, atol=2e-2 if dt == dtypes.bfloat16 else 4e-3, rtol=0)

  def test_uses_nax(self):
    q, k, v = (Tensor.randn(1, 2, 64, 64, dtype=dtypes.half).realize() for _ in range(3))
    self.assertTrue(any(n.startswith("nax_attn") for n in _nax_kernels(q.scaled_dot_product_attention(k, v))))
    with Context(NAX=0): self.assertFalse(_nax_kernels(q.scaled_dot_product_attention(k, v)))

  def test_shapes(self):
    for dt in (dtypes.half, dtypes.bfloat16):
      for causal in (False, True):
        for (B, H, HK, LQ, LK, D, DV) in ((1, 2, 2, 64, 64, 64, 64), (2, 3, 3, 100, 100, 64, 64), (1, 4, 4, 129, 129, 128, 128),
                                          (1, 2, 2, 37, 211, 64, 64), (1, 2, 2, 211, 37, 64, 64), (1, 8, 2, 77, 77, 64, 64),
                                          (1, 2, 2, 48, 48, 80, 80), (1, 2, 2, 40, 40, 64, 96)):
          if causal and LQ != LK: continue
          with self.subTest(dt=dt, causal=causal, shape=(B, H, HK, LQ, LK, D, DV)): self._check(B, H, HK, LQ, LK, D, DV, dt, causal)

  def test_fallbacks(self):
    q, k, v = (Tensor.randn(1, 2, 48, 64, dtype=dtypes.half).realize() for _ in range(3))
    mask = Tensor.randn(1, 1, 48, 48, dtype=dtypes.half).realize()
    self.assertFalse(any(n.startswith("nax_attn") for n in _nax_kernels(q.scaled_dot_product_attention(k, v, attn_mask=mask))))
    # float inputs and a training dropout stay on the generic path
    qf, kf, vf = (Tensor.randn(1, 2, 48, 64).realize() for _ in range(3))
    self.assertFalse(any(n.startswith("nax_attn") for n in _nax_kernels(qf.scaled_dot_product_attention(kf, vf))))
    with Context(TRAINING=1):
      self.assertFalse(any(n.startswith("nax_attn") for n in _nax_kernels(q.scaled_dot_product_attention(k, v, dropout_p=0.1))))
    # dropout_p is a no-op outside of training, so that call is still fused and exact
    out = q.scaled_dot_product_attention(k, v, dropout_p=0.1)
    np.testing.assert_allclose(_np(out), self._ref(_np(q), _np(k), _np(v)), atol=4e-3, rtol=0)
    # a masked call keeps its semantics
    with Context(NAX=0): want = q.scaled_dot_product_attention(k, v, attn_mask=mask).numpy()
    np.testing.assert_allclose(q.scaled_dot_product_attention(k, v, attn_mask=mask).float().numpy(), want, atol=4e-3, rtol=0)

  def test_grad(self):
    for causal in (False, True):
      with self.subTest(causal=causal):
        q0, k0, v0 = (Tensor.randn(1, 2, 48, 64, dtype=dtypes.half).realize() for _ in range(3))
        grads = []
        for nax in (1, 0):
          with Context(NAX=nax):
            q, k, v = (Tensor(t.numpy(), dtype=dtypes.half).realize() for t in (q0, k0, v0))
            q.scaled_dot_product_attention(k, v, is_causal=causal).float().square().sum().backward()
            grads.append([_np(t.grad) for t in (q, k, v)])
        for a, b in zip(*grads):
          np.testing.assert_allclose(a / max(np.abs(b).max(), 1e-6), b / max(np.abs(b).max(), 1e-6), atol=2e-2, rtol=0)

  def test_jit(self):
    q, k, v = (Tensor.randn(1, 2, 100, 64, dtype=dtypes.half).realize() for _ in range(3))
    @TinyJit
    def f(q, k, v): return q.scaled_dot_product_attention(k, v, is_causal=True).realize()
    for _ in range(4):
      q.assign(Tensor.randn(1, 2, 100, 64, dtype=dtypes.half)).realize()
      np.testing.assert_allclose(_np(f(q, k, v)), self._ref(_np(q), _np(k), _np(v), True), atol=4e-3, rtol=0)

@unittest.skipUnless(nax_supported(Device.DEFAULT), "needs Apple10+ neural accelerators")
class TestNAXDecode(unittest.TestCase):
  """native grouped query attention and the split-KV flash decoding kernels (fewer than 16 query rows)"""
  def _qkv(self, B, H, HK, LQ, LK, D, DV, dt):
    return tuple(Tensor.randn(B, h, L, d, dtype=dt).realize() for h, L, d in ((H, LQ, D), (HK, LK, D), (HK, LK, DV)))

  def _check(self, B, H, HK, LQ, LK, D, DV, dt, causal):
    q, k, v = self._qkv(B, H, HK, LQ, LK, D, DV, dt)
    out = q.scaled_dot_product_attention(k, v, is_causal=causal, enable_gqa=H != HK)
    self.assertEqual((out.dtype, out.shape), (dt, (B, H, LQ, DV)))
    kn, vn = (np.repeat(_np(t), H // HK, axis=1) for t in (k, v))
    np.testing.assert_allclose(_np(out), TestNAXSDPA._ref(_np(q), kn, vn, causal), atol=3e-2 if dt == dtypes.bfloat16 else 4e-3, rtol=0)

  def test_uses_decode_kernel(self):
    q, k, v = self._qkv(1, 8, 2, 1, 300, 64, 64, dtypes.half)
    self.assertTrue(any(n.startswith("nax_decode") for n in _nax_kernels(q.scaled_dot_product_attention(k, v, enable_gqa=True))))
    with Context(NAX=0): self.assertFalse(_nax_kernels(q.scaled_dot_product_attention(k, v, enable_gqa=True)))

  def test_shapes(self):
    for dt in (dtypes.half, dtypes.bfloat16):
      for causal in (False, True):
        for (B, H, HK, LQ, LK, D, DV) in ((1, 8, 2, 1, 1, 64, 64), (1, 8, 2, 4, 17, 64, 64), (2, 32, 8, 1, 129, 128, 128),
                                          (1, 32, 4, 7, 2048, 128, 128), (1, 4, 4, 15, 100, 64, 64), (1, 8, 1, 2, 4100, 128, 128),
                                          (1, 6, 2, 3, 333, 80, 80), (1, 4, 2, 1, 70, 64, 96), (1, 2, 2, 5, 40, 33, 33)):
          with self.subTest(dt=dt, causal=causal, shape=(B, H, HK, LQ, LK, D, DV)): self._check(B, H, HK, LQ, LK, D, DV, dt, causal)

  def test_native_gqa_prefill(self):
    for dt in (dtypes.half, dtypes.bfloat16):
      for causal in (False, True):
        with self.subTest(dt=dt, causal=causal): self._check(2, 8, 2, 64, 64, 64, 64, dt, causal)
    q, k, v = self._qkv(1, 8, 2, 64, 64, 64, 64, dtypes.half)
    names = _nax_kernels(q.scaled_dot_product_attention(k, v, enable_gqa=True))
    self.assertTrue(any(n.startswith("nax_attn") and "_gqa_" in n for n in names), names)

  def test_split_path(self):
    # few heads and many keys take the two stage split-KV kernels
    q, k, v = self._qkv(1, 4, 4, 1, 4096, 128, 128, dtypes.half)
    names = _nax_kernels(q.scaled_dot_product_attention(k, v))
    self.assertTrue(any("decode_split" in n for n in names) and any("decode_combine" in n for n in names), names)

  def test_invalid_gqa_falls_back(self):
    q, k, v = self._qkv(1, 6, 4, 1, 32, 64, 64, dtypes.half)
    with self.assertRaises(Exception): q.scaled_dot_product_attention(k, v, enable_gqa=True).realize()

  def test_grad(self):
    for LQ, LK in ((1, 64), (4, 4096)):
      for causal in (False, True):
        with self.subTest(LQ=LQ, LK=LK, causal=causal):
          q0, k0, v0 = self._qkv(1, 8, 2, LQ, LK, 64, 64, dtypes.half)
          grads = []
          for nax in (1, 0):
            with Context(NAX=nax):
              q, k, v = (Tensor(t.numpy(), dtype=dtypes.half).realize() for t in (q0, k0, v0))
              q.scaled_dot_product_attention(k, v, is_causal=causal, enable_gqa=True).float().square().sum().backward()
              grads.append([_np(t.grad) for t in (q, k, v)])
          for a, b in zip(*grads):
            np.testing.assert_allclose(a / max(np.abs(b).max(), 1e-6), b / max(np.abs(b).max(), 1e-6), atol=2e-2, rtol=0)

  def test_jit(self):
    q, k, v = self._qkv(1, 8, 2, 1, 1500, 64, 64, dtypes.half)
    @TinyJit
    def f(q, k, v): return q.scaled_dot_product_attention(k, v, is_causal=True, enable_gqa=True).realize()
    for _ in range(4):
      q.assign(Tensor.randn(1, 8, 1, 64, dtype=dtypes.half)).realize()
      kn, vn = (np.repeat(_np(t), 4, axis=1) for t in (k, v))
      np.testing.assert_allclose(_np(f(q, k, v)), TestNAXSDPA._ref(_np(q), kn, vn, True), atol=4e-3, rtol=0)

if __name__ == "__main__":
  unittest.main()
