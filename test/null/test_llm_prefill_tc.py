import unittest
from unittest import mock
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import Ops
from tinygrad.codegen import to_program, to_program_cache
from tinygrad.helpers import Context, Target
from tinygrad.llm.model import Linear, Transformer, TransformerConfig
from tinygrad.nn.state import get_state_dict, load_state_dict

def cuda_renderer():
  from tinygrad.renderer.cstyle import CUDARenderer
  with mock.patch("tinygrad.runtime.support.compiler_cuda.NVRTCCompiler", **{"return_value.compile_cached.return_value": b""}):
    return CUDARenderer(Target("CUDA", arch="sm_80"))

def prefill_sources(prefill_tc:int, M:int=64) -> list[str]:
  # tinygrad.llm prefill of one F16 llama-shaped block at an int start_pos, rendered for sm_80 with the CTA tensor core pipeline on
  with Context(LLM_PREFILL_TC=prefill_tc):
    cfg = TransformerConfig(num_blocks=1, dim=1024, hidden_dim=2048, n_heads=8, n_kv_heads=2, norm_eps=1e-5, vocab_size=256, head_dim=128,
                            rope_theta=10000.0, rope_dim=128, v_head_dim=128, max_context=128)
    m = Transformer(cfg)
    load_state_dict(m, {k:Tensor.empty(*v.shape, dtype=dtypes.half) for k,v in get_state_dict(m).items()}, strict=False, verbose=False)
    lin = m.forward(Tensor.empty(1, M, dtype=dtypes.int32), Tensor([0.0]), 0).schedule_linear()
  ren, srcs = cuda_renderer(), []
  for k in lin.src:
    if not (k.src and k.src[0].op is Ops.SINK): continue
    to_program_cache.clear()
    with Context(TC_OPT=1, TC_CTA_SMEM=3, TC_CTA_GUARD=6, LLM_PREFILL_TC=prefill_tc):
      srcs.append(next(s.arg for s in to_program(k.src[0], ren).src if s.op is Ops.SOURCE))
  return srcs

class TestLLMPrefillTC(unittest.TestCase):
  def test_prefill_projections_are_cta_tensor_core_gemms(self):
    cta = [s for s in prefill_sources(1) if "mma" in s and "cp.async" in s]
    # q, k/v, wo, the fused gate*up and down projections: staged through shared memory by cp.async, fragments by ldmatrix
    self.assertGreaterEqual(len(cta), 4)
    self.assertTrue(all("ldmatrix" in s for s in cta))

  def test_off_keeps_f32_gemms(self):
    self.assertEqual([s for s in prefill_sources(0) if "cp.async" in s], [])

  def test_prefill_attention_is_tensor_core_flash_attention(self):
    # O30B: on sm_80 with slopkernels, a causal prefill from position 0 runs one mma.sync flash attention kernel over the KV cache
    with mock.patch("tinygrad.llm.model._cuda_sm80", return_value=True), Context(SLOP=1):
      fa = [s for s in prefill_sources(1) if "cuda_flash_attn_w4bk64" in s]
    self.assertEqual(len(fa), 1)
    self.assertIn("mma.sync.aligned.m16n8k16", fa[0])
    self.assertIn("__shfl_xor_sync", fa[0])

  def test_short_prefill_keeps_sdpa(self):
    with mock.patch("tinygrad.llm.model._cuda_sm80", return_value=True), Context(SLOP=1):
      self.assertEqual([s for s in prefill_sources(1, M=32) if "cuda_flash_attn" in s], [])

  def test_decoded_weights_decode_after_their_inputs(self):
    # O30B: each decoded (GGUF-style) weight's half copy runs after its projection input, so a prefill decodes one layer at a time
    # instead of keeping every layer's half weights live at once
    lins = []
    for _ in range(3):
      lin = Linear(64, 64, bias=False)
      lin.weight = Tensor.empty(64, 1, dtype=dtypes.half).realize().float() * Tensor.empty(64, 64, dtype=dtypes.int8).realize().float()
      lins.append(lin)
    with Context(LLM_PREFILL_TC=1):
      x = Tensor.empty(1, 32, 64)
      for lin in lins: x = lin(x).float()
      kerns = [k.src[1:] for k in x.schedule_linear().src if k.src and k.src[0].op is Ops.SINK]
    def is_decode(bufs) -> bool: return any(getattr(b.dtype, "base", b.dtype) == dtypes.int8 for b in bufs)
    # decode, GEMM, decode, GEMM, ...: no two weight decodes back to back
    order = [is_decode(b) for b in kerns if is_decode(b) or len(b) >= 3]
    self.assertEqual(order.count(True), 3)
    self.assertFalse(any(a and b for a, b in zip(order, order[1:])), order)

if __name__ == "__main__":
  unittest.main()
