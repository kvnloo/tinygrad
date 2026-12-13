import unittest
import numpy as np
from tinygrad import Tensor, Device, dtypes, TinyJit, nn
from tinygrad.helpers import Context

def _ref_grad(idx:np.ndarray, g:np.ndarray, vocab:int) -> np.ndarray:
  out = np.zeros((vocab, g.shape[-1]), dtype=np.float64)
  np.add.at(out, idx.reshape(-1), g.reshape(-1, g.shape[-1]).astype(np.float64))
  return out

@unittest.skipUnless(Device.DEFAULT == "METAL", "needs METAL")
class TestMetalEmbeddingBackward(unittest.TestCase):
  def _check(self, vocab, dim, idx_np, wdtype=dtypes.float32, atol=1e-5, rtol=1e-5, jit=False):
    emb = nn.Embedding(vocab, dim)
    emb.weight = emb.weight.cast(wdtype).contiguous().realize()
    g = Tensor.randn(*idx_np.shape, dim).realize()
    gn = g.numpy()
    def step(i):
      emb.weight.grad = None
      out = emb(i)
      (out.float() * g).sum().backward()
      return emb.weight.grad.realize()
    fn = TinyJit(step) if jit else step
    with Context(USE_ATOMICS=1):
      for _ in range(3 if jit else 1):
        got = fn(Tensor(idx_np)).float().numpy().astype(np.float64)
    np.testing.assert_allclose(got, _ref_grad(idx_np, gn, vocab), atol=atol, rtol=rtol)

  def test_duplicates_race(self):
    # thousands of lanes hit the same few rows: any lost update shows up as a wrong count
    idx = np.random.randint(0, 4, size=(4096,)).astype(np.int32)
    self._check(64, 96, idx, atol=1e-2, rtol=1e-4)
    self._check(8, 33, np.zeros(2048, dtype=np.int32), atol=2e-2, rtol=1e-4)

  def test_multidim_indices(self):
    self._check(100, 48, np.random.randint(0, 100, size=(3, 5, 7)).astype(np.int32), atol=1e-4)

  def test_half_weight(self):
    self._check(50, 64, np.random.randint(0, 50, size=(2, 31)).astype(np.int32), wdtype=dtypes.half, atol=2e-2, rtol=2e-2)

  def test_wide_embed(self):
    # embed > 256 uses several column blocks and a ragged tail
    self._check(32, 700, np.random.randint(0, 32, size=(2, 17)).astype(np.int32), atol=1e-4)

  def test_jit(self):
    self._check(40, 64, np.random.randint(0, 40, size=(2, 16)).astype(np.int32), jit=True, atol=1e-4)

  def test_matches_default_path(self):
    idx = Tensor(np.random.randint(0, 30, size=(2, 9)).astype(np.int32))
    g = Tensor.randn(2, 9, 20).realize()
    grads = []
    for atomics in (0, 1):
      with Context(USE_ATOMICS=atomics):
        emb = nn.Embedding(30, 20)
        emb.weight = Tensor(np.arange(30*20, dtype=np.float32).reshape(30, 20) / 600).realize()
        (emb(idx) * g).sum().backward()
        grads.append(emb.weight.grad.numpy())
    np.testing.assert_allclose(grads[0], grads[1], atol=1e-5, rtol=1e-5)

if __name__ == "__main__":
  unittest.main()
