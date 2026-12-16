"""Split-KV decode for scaled_dot_product_attention, built on a coupled online-softmax state (m, l, u) as a mergeable monoid,
in plain tinygrad Tensor ops (no device source strings).

For scores s_i with payloads v_i (a vector of width D, or D=1 for a scalar payload) a state summarizes any set of positions:

    m = max_i s_i                       (running max, -inf for the empty set)
    l = sum_i exp(s_i - m)              (softmax mass relative to m, 0 for the empty set)
    u = sum_i exp(s_i - m) * v_i        (unnormalized payload, 0 for the empty set)

merge(A, B) is associative and commutative with identity E = (-inf, 0, 0):

    m = max(mA, mB);  a = exp(mA - m) if mA != -inf else 0;  b = exp(mB - m) if mB != -inf else 0
    return (m, a*lA + b*lB, a*uA + b*uB)

The identity is guarded BEFORE the subtraction, so merging two empty states never evaluates (-inf) - (-inf). +inf and NaN scores are
not masked: they propagate exactly as they do through exp/sum in a dense softmax (PyTorch semantics).

Readouts: softmax-weighted mean o = u / l (0 when l == 0: an all-masked row, PyTorch's _safe_softmax contract) and the
log-partition lse = m + log(l) (-inf when l == 0).

Everything is computed in float32 regardless of the input dtype.
"""
from __future__ import annotations
import math
from typing import NamedTuple
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes
from tinygrad.helpers import ContextVar
from tinygrad.uop.ops import UOp, sint

NEG_INF = -math.inf


class CoupledSoftmaxState(NamedTuple):
  m: Tensor   # (..., P)       float32
  l: Tensor   # (..., P)       float32
  u: Tensor   # (..., P, D)    float32

  # ---------------------------------------------------------------------------------------------- readouts
  def mean(self, dtype=None) -> Tensor:
    """softmax-weighted payload u / l, 0 for empty rows (NaN still propagates: NaN == 0 is False)"""
    l = self.l.unsqueeze(-1)
    o = (l == 0).where(0.0, self.u / l)
    return o.cast(dtype) if dtype is not None else o

  def lse(self) -> Tensor:
    return (self.l == 0).where(NEG_INF, self.m + self.l.log())


def _shift(x: Tensor, m: Tensor) -> Tensor:
  """exp(x - m) with the empty-state guard: x == -inf -> 0 (never evaluates -inf - -inf)"""
  return (x == NEG_INF).where(0.0, (x - m).exp())


def identity(shape: tuple[int, ...], D: int) -> CoupledSoftmaxState:
  return CoupledSoftmaxState(Tensor.full(shape, NEG_INF, dtype=dtypes.float32), Tensor.zeros(shape, dtype=dtypes.float32),
                             Tensor.zeros(*shape, D, dtype=dtypes.float32))


def merge(A: CoupledSoftmaxState, B: CoupledSoftmaxState) -> CoupledSoftmaxState:
  """binary monoid law (associative, commutative, identity (-inf, 0, 0))"""
  m = A.m.maximum(B.m)
  a, b = _shift(A.m, m), _shift(B.m, m)
  return CoupledSoftmaxState(m, a * A.l + b * B.l, a.unsqueeze(-1) * A.u + b.unsqueeze(-1) * B.u)


def merge_partials(m: Tensor, l: Tensor, u: Tensor, axis: int) -> CoupledSoftmaxState:
  """fold a whole axis of partial states in one shot (the 2nd, tiny kernel of split-KV). `axis` indexes m/l; u has one extra
  trailing payload axis. Equal to merge() folded in any order (see the associativity tests)."""
  axis = axis % m.ndim
  M = m.max(axis=axis, keepdim=True)
  a = _shift(m, M)
  L = (a * l).sum(axis=axis)
  U = (a.unsqueeze(-1) * u).sum(axis=axis)
  return CoupledSoftmaxState(M.squeeze(axis), L, U)


def state_from_scores(s: Tensor, v: Tensor | None) -> CoupledSoftmaxState:
  """state of one chunk: s (..., C) float32 scores (-inf = masked), v (..., C, D) payload or None (D=1 payload of ones: u == l).
  Two reductions over C: the max, then the coupled (l, u) sums that share p = exp(s - m)."""
  m = s.max(axis=-1)
  p = _shift(s, m.unsqueeze(-1))
  l = p.sum(axis=-1)
  if v is None:
    return CoupledSoftmaxState(m, l, l.unsqueeze(-1))
  u = p.unsqueeze(-2).matmul(v, dtype=dtypes.float32).squeeze(-2) if v.dtype != dtypes.float32 else (p.unsqueeze(-2) @ v).squeeze(-2)
  return CoupledSoftmaxState(m, l, u)


def split_axis(x: Tensor, axis: int, S: int, fill: float) -> tuple[Tensor, sint]:
  """pad `axis` (length N) to S*C with `fill` and reshape it into (S, C). Returns (x, C). Empty splits (N < S) are all `fill`.
  N may be symbolic (a KV-cache prefix of length start_pos+T inside TinyJit): then C = ceil(N/S) is symbolic too, the pad amount
  S*C - N is symbolic, and the work scales with the bound N, not with its vmax."""
  axis = axis % x.ndim
  N = x.shape[axis]
  C: sint = (N + (S - 1)) // S if isinstance(N, UOp) else max(1, -(-N // S))
  if isinstance(N, UOp) or S * C != N:
    x = x.pad(tuple((0, S * C - N) if i == axis else None for i in range(x.ndim)), value=fill)
  return x.reshape(*x.shape[:axis], S, C, *x.shape[axis + 1:]), C


def split_softmax_state(s: Tensor, v: Tensor | None, S: int) -> CoupledSoftmaxState:
  """s (..., N) scores, v (..., N, D) payload: per-split partial states (..., S) then merged -> (...,) state"""
  sp, _ = split_axis(s.float(), -1, S, NEG_INF)
  vp = split_axis(v, -2, S, 0.0)[0] if v is not None else None
  st = state_from_scores(sp, vp)
  return merge_partials(st.m, st.l, st.u, axis=-1)

SPLITKV = ContextVar("SPLITKV", 0)  # 0 disables the SDPA split-KV route

# ---------------------------------------------------------------------------- split-KV decode, router, consumer 2
# Play #5 Consumer 1 + 2 and the SDPA router, in plain tinygrad Tensor ops on top of play5_partial_merge (no device source strings).
#
# Consumer 1: split-KV GQA decode (LQ == 1).
#   q (B, Hq, 1, D), k/v (B, Hkv, LK, D). The LK reduction is cut into S splits of C = ceil(LK/S) keys; each split emits fp32 partial
#   (m, l, u) of shape (B, Hkv, G, S[, D]) -> workspace O(S*H*D); a tiny second kernel folds S with merge_partials. GQA is a broadcast
#   (q viewed as (B, Hkv, G, D)), never a repeat_interleave of K/V.
#   Masks: attn_mask (bool keep-mask or additive float, broadcastable to (B, Hq, 1, LK)) and/or absolute positions: key j is visible
#   iff k_pos[j] <= q_pos (causal decode against a KV cache / ring buffer, NOT tinygrad's upper-left tril). Keys with k_pos < 0 or
#   j >= kv_len are "unwritten cache slots": masked AND their V is zeroed so garbage/NaN in a cache tail cannot leak (0 * NaN).
#   User-masked keys keep their V (PyTorch semantics: NaN in V at a masked key still poisons the row in torch's math path too).
#   All-masked SDPA rows follow stock tinygrad. Unmasked +-inf / NaN scores propagate like a dense softmax.
#
# Consumer 2: logsumexp and E_softmax(x)[y] = sum(softmax(x) * y) with the SAME state (payload y of width 1 or D).


# 1 = write the fp32 score row (B, Hq, LK) once instead of recomputing q.k inside the max and the exp passes (one K read, not two)
SPLITKV_MAT = ContextVar("SPLITKV_MAT", 0)


def _keep_bias(attn_mask: Tensor, shape) -> Tensor:
  if attn_mask.dtype == dtypes.bool: return attn_mask.expand(shape)
  return attn_mask.float().expand(shape)


def splitkv_partials(q: Tensor, k: Tensor, v: Tensor, S: int, attn_mask: Tensor | None = None, q_pos=None, k_pos: Tensor | None = None,
                     kv_len=None, scale: float | None = None) -> CoupledSoftmaxState:
  """per-split fp32 partial states: m, l (B, Hkv, G, S); u (B, Hkv, G, S, D)"""
  B, Hq, LQ, D = q.shape
  Hkv, LK = k.shape[1], k.shape[2]
  assert LQ == 1 and Hq % Hkv == 0, (q.shape, k.shape)
  G = Hq // Hkv
  scale = 1.0 / math.sqrt(D) if scale is None else scale
  qg = q.reshape(B, Hkv, G, D)
  # scores (B, Hkv, G, LK): reduce over D only, fp32 accumulate
  s = qg.matmul(k.transpose(-1, -2), dtype=dtypes.float32) * scale
  if SPLITKV_MAT: s = s.contiguous()
  # positions -> keep (Bk, 1, 1, LK) bool, broadcast over heads. Unwritten slots (j >= kv_len or k_pos < 0) also get V zeroed.
  keep = None
  if kv_len is not None: keep = (Tensor.arange(LK, dtype=dtypes.int32).to(q.device) < kv_len).reshape(1, 1, 1, LK)
  kp = None if k_pos is None else k_pos.reshape(-1, 1, 1, LK)
  if kp is not None: keep = (kp >= 0) if keep is None else (keep & (kp >= 0))
  if keep is not None: v = keep.reshape(-1, 1, LK, 1).where(v, 0)
  if q_pos is not None:
    if kp is None: raise ValueError("causal decode needs absolute key positions")
    qp = q_pos if isinstance(q_pos, Tensor) else Tensor([q_pos], dtype=dtypes.int32, device=q.device)
    c = kp <= qp.reshape(-1, 1, 1, 1)
    keep = c if keep is None else (keep & c)
  if keep is not None: s = keep.where(s, NEG_INF)
  if attn_mask is not None:
    am = _keep_bias(attn_mask, (B, Hq, 1, LK)).reshape(B, Hkv, G, LK)
    s = am.where(s, NEG_INF) if am.dtype == dtypes.bool else s + am
  sp, _ = split_axis(s, -1, S, NEG_INF)                       # (B, Hkv, G, S, C)
  vp, _ = split_axis(v, -2, S, 0.0)                           # (B, Hkv, S, C, D)
  return state_from_scores(sp, vp.unsqueeze(2))              # u: (B, Hkv, G, S, D)


def splitkv_decode(q: Tensor, k: Tensor, v: Tensor, S: int, attn_mask: Tensor | None = None, q_pos=None, k_pos: Tensor | None = None,
                   kv_len=None, scale: float | None = None, realize_partials: bool = True) -> Tensor:
  """(B, Hq, 1, D) output in q.dtype. realize_partials=True forces the 2-kernel shape (partials, then the tiny merge)."""
  B, Hq, _, D = q.shape
  st = splitkv_partials(q, k, v, S, attn_mask, q_pos, k_pos, kv_len, scale)
  if realize_partials: st = CoupledSoftmaxState(*(t.contiguous() for t in st))
  merged = merge_partials(st.m, st.l, st.u, axis=-1)
  # Match the stock softmax NaN on a fully masked row, even when adjacent rows have valid keys.
  return (merged.u / merged.l.unsqueeze(-1)).cast(q.dtype).reshape(B, Hq, 1, D)


# ============================================================================================ auto split selection
SPLIT_TABLE: dict[str, dict[int, int]] = {}  # device class -> {LK upper bound: S}; measured tables (split_table.json) override the rule


def auto_splits(LK: int, keys_per_split: int = 64, smax: int = 64) -> int:
  """default rule: power of two S with ~keys_per_split keys per split, clamped to [2, smax] (LK 1024 -> 16, 2048 -> 32, >= 4096 -> 64).
  Calibrated on an L4 canary (LK 2049: S=32 4.6x vs stock, S=8 only 1.9x) and M-series Metal; S = 1 and S = 4 produce badly ordered
  PV kernels and are avoided. A measured per-device table (split_table.json) overrides the rule."""
  S = 2
  while S * 2 <= smax and S * 2 * keys_per_split <= LK: S *= 2
  return S


def pick_splits(LK: int, table: dict[int, int] | None = None) -> int:
  if not table: return auto_splits(LK)
  for bound, S in sorted((int(b), s) for b, s in table.items()):
    if LK <= bound: return S
  return auto_splits(LK)


# ============================================================================================ SDPA router (pattern-matcher prototype)
SPLITKV_MIN_LK = 1024
SPLITKV_S = ContextVar("SPLITKV_S", 0)  # >0 forces the split count of the symbolic route


def symbolic_splits(lk_max: int) -> int:
  """split count for a symbolic KV length (start_pos+1 inside TinyJit). S is static so the JIT graph never changes; C = ceil(LK/S) is
  symbolic, so a short prefix does short work. S in {4, 8, 16}: Llama-3.2-1B decode has Hq = 32 heads, so S = 16 gives 512 independent
  partial reductions at LK = 8192 (C = 512) versus 32 for the stock softmax."""
  if SPLITKV_S.value > 0: return SPLITKV_S.value
  return 16 if lk_max >= 4096 else 8 if lk_max >= 2048 else 4


def _route_len(LK: sint) -> int | None:
  """static LK, or the vmax of a symbolic LK; None when the length is not something the router understands"""
  if isinstance(LK, int): return LK
  if isinstance(LK, UOp) and isinstance(LK.vmax, int): return LK.vmax
  return None


def route_sdpa(q: Tensor, k: Tensor, v: Tensor, attn_mask=None, dropout_p=0.0, is_causal=False, enable_gqa=False, scale=None,
               table=None, amd=False) -> Tensor | None:
  """Return a split-KV result when the ordinary SDPA call is a safe decode; None = fall back to the stock SDPA graph.
  Safe: LQ == 1, 4-D, no dropout, not is_causal (tinygrad's is_causal with LQ == 1 means 'only key 0': keep stock semantics),
  mask bool/float broadcastable to (B, Hq, 1, LK), LK >= SPLITKV_MIN_LK, not the AMD flash_decode path, Hq % Hkv == 0."""
  amd = amd or str(q.device).split(":")[0] == "AMD"
  if amd or dropout_p != 0.0 or is_causal or q.ndim != 4 or k.ndim != 4 or v.ndim != 4: return None
  B, Hq, LQ, D = q.shape
  if not all(isinstance(x, int) and x > 0 for x in (*q.shape, *k.shape[:2], k.shape[-1], *v.shape[:2], v.shape[-1])): return None
  if not (q.device == k.device == v.device and isinstance(q.device, str) and q.dtype == k.dtype == v.dtype): return None
  if q.dtype not in (dtypes.float16, dtypes.float32, dtypes.bfloat16) or k.shape[0] != B or v.shape[0] != B or v.shape[-1] != D: return None
  if LQ != 1 or k.shape[-1] != D or v.shape[-2] != k.shape[-2] or k.shape[1] != v.shape[1]: return None
  Hkv, LK = k.shape[1], k.shape[-2]
  if not isinstance(Hkv, int) or not isinstance(Hq, int) or (lk := _route_len(LK)) is None: return None
  if isinstance(LK, UOp) and LK.vmin < 1: return None
  if lk < SPLITKV_MIN_LK or Hq % Hkv or (Hkv != Hq and not enable_gqa): return None
  if attn_mask is not None:
    if attn_mask.device not in (None, q.device) or attn_mask.dtype not in (dtypes.bool, dtypes.float32, q.dtype): return None
    try: attn_mask.expand(B, Hq, 1, LK)
    except Exception: return None
  S = pick_splits(lk, table) if isinstance(LK, int) else symbolic_splits(lk)
  return splitkv_decode(q, k, v, S, attn_mask=attn_mask, scale=scale) if 1 < S <= lk else None
