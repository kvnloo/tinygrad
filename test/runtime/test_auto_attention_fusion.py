import math, unittest
import numpy as np
from tinygrad import Tensor, dtypes, Device
from tinygrad.uop.ops import Ops
from tinygrad.helpers import Context

# plain attention built from ordinary matmuls and softmax (no scaled_dot_product_attention, no flags)
def attention(q:Tensor, k:Tensor, v:Tensor, mask:Tensor|None=None) -> Tensor:
  qk = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
  if mask is not None: qk = qk + mask
  return qk.softmax(-1) @ v

def kernels(t:Tensor|list[Tensor]):
  linear, _ = Tensor.linear_with_externs(*t) if isinstance(t, list) else t.linear_with_externs()
  return [c for c in linear.src if c.src[0].op is Ops.SINK]

# linear_with_externs consumes the graph: schedule once per tensor and reuse the kernel list
def bufs(ks): return [a for c in ks for a in c.src[1:] if hasattr(a, "shape")]
def max_buf_numel(ks) -> int: return max(a.max_numel() for a in bufs(ks))
def has_score_buf(ks, n:int) -> bool: return any(a.max_numel() == n for a in bufs(ks))

B, H, S, D = 1, 2, 64, 16

def qkv(dtype=dtypes.float32, s=S):
  Tensor.manual_seed(0)
  return [Tensor.randn(B, H, s, D, dtype=dtype).realize() for _ in range(3)]

class TestAutoAttentionFusion(unittest.TestCase):
  def setUp(self):
    self.ctx = Context(CACHELEVEL=0, FUSE_ATTENTION=1)
    self.ctx.__enter__()
  def tearDown(self): self.ctx.__exit__(None, None, None)

  def test_off_by_default(self):
    # measured slower than the unfused schedule on CPU, so the fusion is opt-in
    # own shape: the rewrite cache is keyed on the graph, not on ContextVars, so a shared shape would hand later tests this unfused result
    q, k, v = qkv(s=40)
    with Context(FUSE_ATTENTION=0): ks = kernels(attention(q, k, v))
    self.assertEqual(len(ks), 4)
    self.assertTrue(has_score_buf(ks, B * H * 40 * 40))

  def test_one_kernel_no_score_matrix(self):
    q, k, v = qkv()
    ks = kernels(attention(q, k, v))
    # the S x S score matrix must never be a kernel buffer, and the chain is one kernel
    self.assertLess(max_buf_numel(ks), B * H * S * S)
    self.assertEqual(len(ks), 1)

  def test_causal_mask_one_kernel(self):
    q, k, v = qkv()
    mask = Tensor.ones(S, S, dtype=dtypes.bool).tril().where(0, -math.inf)
    ks = kernels(attention(q, k, v, mask))
    # one kernel builds the S x S mask (a real input, not the B*H*S*S scores), one is the fused attention
    self.assertEqual(len(ks), 2)
    self.assertLess(max_buf_numel(ks), B * H * S * S)

  def test_half_inputs_one_kernel(self):
    q, k, v = qkv(dtypes.half)
    self.assertEqual(len(kernels(attention(q, k, v))), 1)

  # negative cases: the guard must leave these graphs alone
  def test_probs_also_needed_not_fused_away(self):
    q, k, v = qkv()
    qk = (q @ k.transpose(-2, -1)) * (D ** -0.5)
    p = qk.softmax(-1)
    out = p @ v
    # p is an output: its S x S buffer must exist
    self.assertTrue(has_score_buf(kernels([out, p]), B * H * S * S))

  def test_non_softmax_chain_unchanged(self):
    q, k, v = qkv()
    out = ((q @ k.transpose(-2, -1)).relu() / 7.0) @ v
    self.assertTrue(has_score_buf(kernels(out), B * H * S * S))

  def test_reduce_axis_not_contracted_axis_unchanged(self):
    Tensor.manual_seed(0)
    q, k, v = Tensor.randn(B, H, 64, D).realize(), Tensor.randn(B, H, 48, D).realize(), Tensor.randn(B, H, 48, D).realize()
    # softmax over the query axis (64), not the key axis (48) that @ v contracts
    out = (q @ k.transpose(-2, -1)).softmax(-2) @ v
    self.assertTrue(has_score_buf(kernels(out), B * H * 64 * 48))

  def test_long_head_dim_not_fused(self):
    # recomputing a deep matmul three times costs more than the score matrix it saves
    Tensor.manual_seed(0)
    q, k, v = [Tensor.randn(1, 1, 64, 1024).realize() for _ in range(3)]
    self.assertTrue(has_score_buf(kernels(attention(q, k, v)), 64 * 64))

@unittest.skipIf(Device.DEFAULT == "NULL", "parity needs a real backend")
class TestAutoAttentionParity(unittest.TestCase):
  def setUp(self):
    self.ctx = Context(CACHELEVEL=0, FUSE_ATTENTION=1)
    self.ctx.__enter__()
  def tearDown(self): self.ctx.__exit__(None, None, None)

  def ref(self, q, k, v, mask=None):
    qn, kn, vn = q.numpy().astype(np.float64), k.numpy().astype(np.float64), v.numpy().astype(np.float64)
    s = qn @ kn.swapaxes(-1, -2) / math.sqrt(qn.shape[-1])
    if mask is not None: s = s + mask.numpy()
    p = np.exp(s - s.max(-1, keepdims=True))
    return (p / p.sum(-1, keepdims=True)) @ vn

  def test_parity_f32(self):
    q, k, v = qkv()
    np.testing.assert_allclose(attention(q, k, v).numpy(), self.ref(q, k, v), atol=1e-5, rtol=1e-5)

  def test_parity_causal(self):
    q, k, v = qkv()
    mask = Tensor.ones(S, S, dtype=dtypes.bool).tril().where(0, -math.inf)
    np.testing.assert_allclose(attention(q, k, v, mask).numpy(), self.ref(q, k, v, mask), atol=1e-5, rtol=1e-5)

  def test_parity_large_scores_stable(self):
    # scores of magnitude ~1e3: an exp without the running max would overflow
    q, k, v = qkv()
    q, k = q * 40, k * 40
    out = attention(q, k, v).numpy()
    self.assertTrue(np.isfinite(out).all())
    np.testing.assert_allclose(out, self.ref(q, k, v), atol=1e-4, rtol=1e-4)

  def test_parity_half(self):
    q, k, v = qkv(dtypes.half)
    np.testing.assert_allclose(attention(q, k, v).numpy().astype(np.float32), self.ref(q, k, v), atol=2e-2, rtol=2e-2)

  def test_parity_matches_sdpa(self):
    q, k, v = qkv()
    np.testing.assert_allclose(attention(q, k, v).numpy(), q.scaled_dot_product_attention(k, v).numpy(), atol=1e-5, rtol=1e-5)

  def test_parity_non_multiple_seqlen(self):
    q, k, v = qkv(s=37)
    np.testing.assert_allclose(attention(q, k, v).numpy(), self.ref(q, k, v), atol=1e-5, rtol=1e-5)

if __name__ == "__main__":
  unittest.main()
