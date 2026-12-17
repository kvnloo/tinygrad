import unittest
import numpy as np
from tinygrad import Device, Tensor, dtypes
from tinygrad.helpers import Context
from tinygrad.llm.model import Transformer, TransformerConfig
from tinygrad.nn.state import get_state_dict, load_state_dict

def linear(w:Tensor, x:Tensor) -> Tensor:
  from tinygrad.llm.model import Linear
  lin = Linear(w.shape[1], w.shape[0], bias=False)
  lin.weight = w
  return lin(x)

class TestLLMPrefillTC(unittest.TestCase):
  def setUp(self):
    self.rng = np.random.default_rng(0)
    self.x = self.rng.standard_normal((1, 16, 64)).astype(np.float32)

  def test_half_weight_prefill_is_half_gemm(self):
    w = self.rng.standard_normal((32, 64)).astype(np.float16)
    with Context(LLM_PREFILL_TC=1): out = linear(Tensor(w), Tensor(self.x))
    self.assertEqual(out.dtype, dtypes.half)
    np.testing.assert_allclose(out.float().numpy(), self.x.astype(np.float16).astype(np.float32) @ w.astype(np.float32).T, atol=5e-2, rtol=1e-2)

  def test_decoded_weight_prefill_casts_once_to_half(self):
    # a lazy GGUF-style decoded weight: int8 values times per-row f32 scales, an f32 expression
    q, s = self.rng.integers(-127, 128, (32, 64)).astype(np.int8), (self.rng.random((32, 1)) / 64).astype(np.float32)
    with Context(LLM_PREFILL_TC=1): out = linear(Tensor(s) * Tensor(q).float(), Tensor(self.x))
    self.assertEqual(out.dtype, dtypes.half)
    np.testing.assert_allclose(out.float().numpy(), self.x @ (s * q.astype(np.float32)).T, atol=5e-2, rtol=2e-2)

  def test_prefill_gated_activation_half_sigmoid_tail(self):
    # half sigmoid(g) flushes to 0 below g ~ -11.1 (exp(-g) overflows), Qwen2.5's large up turns the lost silu tail into a 1% FFN error
    from types import SimpleNamespace
    from tinygrad.llm.model import gated_activation
    g = np.concatenate([np.full((16, 8), -12.0), self.rng.standard_normal((16, 56)) * 3], -1).astype(np.float16)
    u = np.concatenate([np.full((16, 8), 200.0), self.rng.standard_normal((16, 56)) * 3], -1).astype(np.float16)
    cfg = SimpleNamespace(swiglu_alpha=1.0, swiglu_limit=None, swiglu_up_bias=0.0, situ=None)
    with Context(LLM_PREFILL_TC=1): out = gated_activation(Tensor(g)[None], Tensor(u)[None], cfg)
    self.assertEqual(out.dtype, dtypes.half)
    g64, u64 = g.astype(np.float64), u.astype(np.float64)
    np.testing.assert_allclose(out.float().numpy()[0], g64 / (1 + np.exp(-g64)) * u64, atol=1e-3, rtol=2e-3)

  def test_decode_row_unchanged(self):
    w, x = self.rng.standard_normal((32, 64)).astype(np.float16), self.x[:, :1]
    with Context(LLM_PREFILL_TC=0): ref = linear(Tensor(w), Tensor(x)).numpy()
    with Context(LLM_PREFILL_TC=1): out = linear(Tensor(w), Tensor(x))
    self.assertEqual(out.dtype, dtypes.float)
    np.testing.assert_array_equal(out.numpy(), ref)

  def test_transformer_prefill_matches(self):
    cfg = TransformerConfig(num_blocks=1, dim=64, hidden_dim=128, n_heads=4, n_kv_heads=2, norm_eps=1e-5, vocab_size=97, head_dim=16,
                            rope_theta=10000.0, rope_dim=16, v_head_dim=16, max_context=32)
    sd = {k:self.rng.standard_normal(v.shape).astype(np.float16) * 0.1 for k,v in get_state_dict(Transformer(cfg)).items()}
    toks, outs = Tensor(self.rng.integers(0, 97, (1, 16)).astype(np.int32)), []
    for on in (0, 1):
      with Context(LLM_PREFILL_TC=on):
        m = Transformer(cfg)
        load_state_dict(m, {k:Tensor(v) for k,v in sd.items()}, strict=False, verbose=False)
        outs.append(m.forward(toks, Tensor([0.0]), 0).item())
    self.assertEqual(outs[0], outs[1])

  @unittest.skipUnless(Device.DEFAULT == "CUDA", "needs the sm_80 tensor core flash attention kernel")
  def test_flash_attention_prefill_matches_sdpa(self):
    # O30B: the TC flash attention prefill (S >= 64) against the SDPA prefill, same weights, same tokens
    cfg = TransformerConfig(num_blocks=1, dim=512, hidden_dim=1024, n_heads=4, n_kv_heads=2, norm_eps=1e-5, vocab_size=97, head_dim=128,
                            rope_theta=10000.0, rope_dim=128, v_head_dim=128, max_context=256)
    sd = {k:self.rng.standard_normal(v.shape).astype(np.float16) * 0.05 for k,v in get_state_dict(Transformer(cfg)).items()}
    toks, outs = Tensor(self.rng.integers(0, 97, (1, 100)).astype(np.int32)), []
    for slop in (0, 1):
      with Context(LLM_PREFILL_TC=1, SLOP=slop):
        m = Transformer(cfg)
        load_state_dict(m, {k:Tensor(v) for k,v in sd.items()}, strict=False, verbose=False)
        outs.append(m.forward(toks, Tensor([0.0]), 0).item())
    self.assertEqual(outs[0], outs[1])

if __name__ == "__main__":
  unittest.main()
