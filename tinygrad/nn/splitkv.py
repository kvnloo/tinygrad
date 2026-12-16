"""Split-KV decode for scaled_dot_product_attention.

A single query over a long KV cache is one long reduction. Cut the key axis into S splits, emit a float32 partial
softmax state (m, l, u) per split, then fold the splits in a tiny second kernel:

    m = max_i s_i,  l = sum_i exp(s_i - m),  u = sum_i exp(s_i - m) * v_i

Folding is associative with identity (-inf, 0, 0). exp(x - m) is guarded at x == -inf so an empty split never
evaluates -inf - -inf. Unmasked +inf/NaN scores propagate like a dense softmax, and an all-masked row returns 0.
"""
import math
from typing import NamedTuple
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes
from tinygrad.helpers import ContextVar

SPLITKV = ContextVar("SPLITKV", 1)
SPLITKV_MIN_LK = 1024

class SoftmaxState(NamedTuple):
  m: Tensor  # (..., P)
  l: Tensor  # (..., P)
  u: Tensor  # (..., P, D)
  def mean(self, dtype=None) -> Tensor:
    l = self.l.unsqueeze(-1)
    o = (l == 0).where(0.0, self.u / l)
    return o if dtype is None else o.cast(dtype)

def _shift(x:Tensor, m:Tensor) -> Tensor: return (x == -math.inf).where(0.0, (x - m).exp())

def merge_partials(st:SoftmaxState, axis:int) -> SoftmaxState:
  axis = axis % st.m.ndim
  M = st.m.max(axis=axis, keepdim=True)
  a = _shift(st.m, M)
  return SoftmaxState(M.squeeze(axis), (a * st.l).sum(axis=axis), (a.unsqueeze(-1) * st.u).sum(axis=axis))

def state_from_scores(s:Tensor, v:Tensor) -> SoftmaxState:
  m = s.max(axis=-1)
  p = _shift(s, m.unsqueeze(-1))
  return SoftmaxState(m, p.sum(axis=-1), p.unsqueeze(-2).matmul(v, dtype=dtypes.float32).squeeze(-2))

def split_axis(x:Tensor, axis:int, S:int, fill:float) -> Tensor:
  axis = axis % x.ndim
  N = x.shape[axis]
  C = max(1, -(-N // S))
  if S * C != N: x = x.pad(tuple((0, S * C - N) if i == axis else None for i in range(x.ndim)), value=fill)
  return x.reshape(*x.shape[:axis], S, C, *x.shape[axis + 1:])

def splitkv_decode(q:Tensor, k:Tensor, v:Tensor, S:int, attn_mask:Tensor|None=None, scale:float|None=None) -> Tensor:
  """q (B, Hq, 1, D), k/v (B, Hkv, LK, D) -> (B, Hq, 1, D). GQA is a broadcast of q over (Hkv, G), never a repeat of K/V."""
  B, Hq, _, D = q.shape
  Hkv, LK = k.shape[1], k.shape[2]
  G = Hq // Hkv
  s = q.reshape(B, Hkv, G, D).matmul(k.transpose(-1, -2), dtype=dtypes.float32) * (1.0 / math.sqrt(D) if scale is None else scale)
  if attn_mask is not None:
    am = attn_mask.expand(B, Hq, 1, LK).reshape(B, Hkv, G, LK)
    s = am.where(s, -math.inf) if am.dtype == dtypes.bool else s + am.float()
  st = state_from_scores(split_axis(s, -1, S, -math.inf), split_axis(v, -2, S, 0.0).unsqueeze(2))  # u: (B, Hkv, G, S, D)
  st = SoftmaxState(*(t.contiguous() for t in st))
  return merge_partials(st, -1).mean(q.dtype).reshape(B, Hq, 1, D)

def auto_splits(LK:int, keys_per_split:int=64, smax:int=64) -> int:
  """power of two S with ~keys_per_split keys per split, clamped to [2, smax] (LK 1024 -> 16, 2048 -> 32, >= 4096 -> 64)"""
  S = 2
  while S * 2 <= smax and S * 2 * keys_per_split <= LK: S *= 2
  return S

def route_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, enable_gqa=False) -> Tensor|None:
  """split-KV result for a long single-query decode, None falls back to the stock SDPA graph"""
  if not isinstance(q, Tensor) or dropout_p != 0.0 or is_causal or q.ndim != 4 or k.ndim != 4: return None
  if "AMD" in str(q.device): return None
  B, Hq, LQ, D = q.shape
  if LQ != 1 or k.shape[-1] != D or v.shape[-2] != k.shape[-2] or k.shape[1] != v.shape[1]: return None
  Hkv, LK = k.shape[1], k.shape[-2]
  if not isinstance(LK, int) or LK < SPLITKV_MIN_LK or Hq % Hkv or (Hkv != Hq and not enable_gqa): return None
  if attn_mask is not None:
    try: attn_mask.expand(B, Hq, 1, LK)
    except (ValueError, RuntimeError): return None
  return splitkv_decode(q, k, v, auto_splits(LK), attn_mask)
