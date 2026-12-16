# split-KV SDPA route under TinyJit with a symbolic start_pos (KV-cache prefix of length sp+1, as in tinygrad.llm decode)
import unittest
import numpy as np
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.engine import realize
from tinygrad.helpers import Context
from tinygrad.nn import splitkv as skv

def ref_attn(q:np.ndarray, k:np.ndarray, v:np.ndarray, keep:np.ndarray|None=None) -> np.ndarray:
  # q (B,Hq,1,D), k/v (B,Hkv,L,D), keep (L,) bool
  G = q.shape[1] // k.shape[1]
  k, v = np.repeat(k, G, axis=1).astype(np.float64), np.repeat(v, G, axis=1).astype(np.float64)
  s = (q.astype(np.float64) @ k.transpose(0, 1, 3, 2)) / np.sqrt(q.shape[-1])
  if keep is not None: s = np.where(keep, s, -np.inf)
  mx = s.max(-1, keepdims=True)
  if np.isinf(mx).all(): return np.zeros(q.shape)
  p = np.exp(s - mx)
  return (p / p.sum(-1, keepdims=True)) @ v

class _Counter:
  def __init__(self): self.calls, self.hits, self.orig = 0, 0, skv.route_sdpa
  def __enter__(self):
    def counted(*a, **kw):
      self.calls += 1
      r = self.orig(*a, **kw)
      if r is not None: self.hits += 1
      return r
    skv.route_sdpa = counted
    return self
  def __exit__(self, *_): skv.route_sdpa = self.orig

class TestSymbolicSplitKV(unittest.TestCase):
  def setUp(self): self.enterContext(Context(SPLITKV=1))

  B, Hq, Hkv, D = 1, 8, 2, 16

  def _cache(self, MAX:int, seed:int=0):
    rng = np.random.default_rng(seed)
    k = rng.standard_normal((self.B, self.Hkv, MAX, self.D)).astype(np.float32)
    v = rng.standard_normal((self.B, self.Hkv, MAX, self.D)).astype(np.float32)
    return k, v, Tensor(k).realize(), Tensor(v).realize()

  def _decode(self, MAX:int, steps:list[int], mask_fn=None, seed:int=0):
    k, v, tk, tv = self._cache(MAX, seed)
    rng = np.random.default_rng(seed + 1)
    @TinyJit
    def step(q:Tensor, sp:UOp) -> Tensor:
      LK = sp + 1
      kk, vv = tk[:, :, 0:LK], tv[:, :, 0:LK]
      m = None if mask_fn is None else mask_fn(LK)
      return q.scaled_dot_product_attention(kk, vv, attn_mask=m, enable_gqa=True).realize()
    outs, n_compiled = [], []
    with _Counter() as c:
      for p in steps:
        qn = rng.standard_normal((self.B, self.Hq, 1, self.D)).astype(np.float32)
        out = step(Tensor(qn).realize(), UOp.variable("sp", 0, MAX - 1).bind(p)).numpy()
        keep = None if mask_fn is None else mask_fn(p + 1, numpy=True)
        outs.append((out, ref_attn(qn, k[:, :, :p + 1], v[:, :, :p + 1], keep)))
        n_compiled.append(len(realize.runtime_cache))
    return outs, n_compiled, c, step

  def test_jit_64_steps_route_and_parity(self):
    MAX = 2048
    steps = [512 + 23 * i for i in range(63)] + [MAX - 1]
    outs, n_compiled, c, step = self._decode(MAX, steps)
    self.assertGreater(c.hits, 0)
    self.assertEqual(c.hits, c.calls)  # every traced SDPA took the split-KV route
    self.assertEqual(len(set(n_compiled[2:])), 1)  # 0 recompiles after capture
    for got, want in outs:
      self.assertFalse(np.isnan(got).any())
      np.testing.assert_allclose(got, want, atol=2e-5, rtol=1e-4)

  def test_short_prefix_empty_splits(self):
    # LK = 1..5 with S = 8: most splits hold only padding (m = -inf, l = 0): no NaN, exact softmax of the real keys
    with Context(SPLITKV_S=8):
      outs, *_ = self._decode(1024, [0, 1, 2, 4, 0, 3])
    for got, want in outs:
      self.assertFalse(np.isnan(got).any())
      np.testing.assert_allclose(got, want, atol=2e-5, rtol=1e-4)

  def test_masked_whole_splits(self):
    # a bool keep-mask that drops entire splits (every key in a split masked)
    def mask_fn(LK, numpy=False):
      if numpy: return (np.arange(LK) % 512) < 64
      return ((Tensor.arange(LK) % 512) < 64).reshape(1, 1, 1, LK)
    outs, _, c, _ = self._decode(4096, [700, 1500, 4095], mask_fn=mask_fn)
    self.assertEqual(c.hits, c.calls)
    for got, want in outs:
      self.assertFalse(np.isnan(got).any())
      np.testing.assert_allclose(got, want, atol=2e-5, rtol=1e-4)

  def test_router_symbolic_rules(self):
    q = Tensor.empty(1, 8, 1, 16)
    small = Tensor.empty(1, 2, 512, 16)
    sp = UOp.variable("sp2", 0, 511).bind(7)
    self.assertIsNone(skv.route_sdpa(q, small[:, :, 0:sp+1], small[:, :, 0:sp+1], enable_gqa=True))  # vmax < SPLITKV_MIN_LK
    big = Tensor.empty(1, 2, 8192, 16)
    sp = UOp.variable("sp3", 0, 8191).bind(7)
    self.assertIsNotNone(skv.route_sdpa(q, big[:, :, 0:sp+1], big[:, :, 0:sp+1], enable_gqa=True))
    self.assertIsNone(skv.route_sdpa(q, big[:, :, 0:sp+1], big[:, :, 0:sp+1], enable_gqa=False))  # GQA not requested
    self.assertEqual([skv.symbolic_splits(n) for n in (1024, 2048, 8192)], [4, 8, 16])

  def test_half_cache(self):
    k, v, _, _ = self._cache(2048, 3)
    tk, tv = Tensor(k, dtype=dtypes.half).realize(), Tensor(v, dtype=dtypes.half).realize()
    q = np.random.default_rng(4).standard_normal((1, 8, 1, 16)).astype(np.float32)
    sp = UOp.variable("sp4", 0, 2047).bind(1500)
    with _Counter() as c:
      out = Tensor(q, dtype=dtypes.half).scaled_dot_product_attention(tk[:, :, 0:sp+1], tv[:, :, 0:sp+1], enable_gqa=True).numpy()
    self.assertEqual(c.hits, 1)
    want = ref_attn(q.astype(np.float16), k.astype(np.float16)[:, :, :1501], v.astype(np.float16)[:, :, :1501])
    np.testing.assert_allclose(out, want, atol=2e-3, rtol=1e-2)

  def test_fallback(self):
    q, k = Tensor.empty(1,8,1,16), Tensor.empty(1,2,1024,16)
    for v in (Tensor.empty(1,2,1024,32), Tensor.empty(2,1024,16), Tensor.empty(2,2,1024,16), k.half(), k[:,:,:1023], k.to("CPU:1")):
      assert skv.route_sdpa(q,k,v,enable_gqa=True) is None
    for kw in ({"dropout_p":0.1}, {"is_causal":True}, {"table":{1024:1025}}):
      assert skv.route_sdpa(q,k,k,enable_gqa=True,**kw) is None
    for n in (1023,1024,1025):
      t = Tensor.empty(1,2,n,16)
      assert (skv.route_sdpa(q,t,t,enable_gqa=True) is not None) == (n>=1024)
    for h in (0,3):
      t = Tensor.empty(1,h,1024,16)
      assert skv.route_sdpa(q,t,t,enable_gqa=True) is None

  def test_stock_masks(self):
    q, k, v = Tensor.randn(1,2,1,16), Tensor.randn(1,2,1024,16), Tensor.randn(1,2,1024,16)
    for m in (Tensor.zeros(1024,dtype=dtypes.bool), Tensor([False,True]).reshape(1,2,1,1), Tensor.arange(1024).float() * -0.1):
      with Context(SPLITKV=0): ref = q.scaled_dot_product_attention(k,v,attn_mask=m).numpy()
      got = q.scaled_dot_product_attention(k,v,attn_mask=m).numpy()
      np.testing.assert_allclose(got, ref, atol=2e-5, equal_nan=True)
