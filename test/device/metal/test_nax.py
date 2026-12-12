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

if __name__ == "__main__":
  unittest.main()
