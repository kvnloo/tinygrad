"""CUDA sm_80 templated kernels: tensor core (mma.sync m16n8k16, f16 -> f32) causal GQA flash attention for tinygrad.llm prefill.

One block computes BQ = 16 * W query rows of one head; its warps share the K/V tiles of BK keys staged in shared memory. Each warp
keeps its Q fragments, the score tiles, P and the output accumulators in registers: the m16n8 score accumulators of a K-wide key
slice are already the m16n8k16 A fragment of P @ V in the same lane. The online softmax runs in base 2 with warp shuffles for the
row max and row sum. Causal blocks launch longest first. Q is (H, L, D), the KV cache (2, 1, H_KV, n_ctx, D) and O (L, H * D)."""
import functools, math
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.renderer.tc import TensorCore, cuda_sm80
from tinygrad.uop.ops import AxisType, KernelInfo

WARP, LOG2E, PAD = 32, 1.4426950408889634, 8
TC = next(t for t in cuda_sm80 if t.dims == (8, 16, 16) and t.dtype_in == dtypes.half and t.dtype_out == dtypes.float)

class _Frag:
  """lane/element -> tile coordinates of one tensor core operand. op 0: A (m, k), 1: B (k, n), 2: C (m, n)"""
  def __init__(self, tc:TensorCore, op:int):
    self.bits, self.axes = (tc.frag_a, tc.frag_b, tc.frag_c)[op][0], ("mk", "kn", "mn")[op]
    self.elems = [tuple(c) for c in tc.frag_coords()[op][0]]
    self.n = len(self.elems)

  def lane(self, lane:UOp) -> tuple[UOp, UOp]:
    """Each run of consecutive lane bits mapping to consecutive coordinate bits becomes one divmod term (tight bounds, no stray %)."""
    out = []
    for d in self.axes:
      acc, j = UOp.const(0, dtypes.int), 0
      while j < len(self.bits):
        if self.bits[j][0] != d:
          j += 1
          continue
        p0, k = int(self.bits[j][1:]), 1
        while j + k < len(self.bits) and self.bits[j + k][0] == d and int(self.bits[j + k][1:]) == p0 + k: k += 1
        acc, j = acc + ((lane // (1 << j)) % (1 << k)) * (1 << p0), j + k
      out.append(acc)
    return out[0], out[1]

  def lane_coords(self, lane:int) -> tuple[int, int]:
    a, b = (sum(((lane >> j) & 1) << int(bit[1:]) for j, bit in enumerate(self.bits) if bit[0] == d) for d in self.axes)
    return a, b

  def xor_masks(self, d:str) -> list[int]: return [1 << j for j, c in enumerate(self.bits) if c[0] == d]

def _p_fragment_map(fa:_Frag, fc:_Frag, N:int, K:int) -> list[tuple[int, int]]:
  """For each A element (m, k) of a K-wide key slice: the (score tile, accumulator element) holding it in the same lane."""
  found = None
  for lane in range(WARP):
    (am, ak), (cm, cn) = fa.lane_coords(lane), fc.lane_coords(lane)
    cur = []
    for m, k in fa.elems:
      hit = [(j, e) for j in range(K // N) for e, (em, en) in enumerate(fc.elems) if (cm + em, j * N + cn + en) == (am + m, ak + k)]
      assert len(hit) == 1, "P is not lane-local in this tensor core layout"
      cur.append(hit[0])
    assert found in (None, cur), "P is not lane-invariant in this tensor core layout"
    found = cur
  assert found is not None
  return found

def _mma(a:list[UOp], b:list[UOp], c:list[UOp]) -> list[UOp]:
  out = UOp.wmma(UOp.stack(*a), UOp.stack(*b), UOp.stack(*c), TC.dims, TC.threads)
  return [out[i] for i in range(len(c))]

def _warp_allreduce(v:UOp, masks:list[int], op) -> UOp:
  for msk in masks: v = op(v, UOp.native("__shfl_xor_sync(0xffffffffu, {0}, {1})", dtype=dtypes.float, fmt=True).call(v, UOp.const(msk, dtypes.int)))
  return v

def _reg(n:int, slot:int, init:float|None=None, *deps:UOp, dt=dtypes.float) -> UOp:
  r = UOp.placeholder((n,), dt, slot, addrspace=AddrSpace.REG)
  return r if init is None else r.after((r.after(*deps) if deps else r).store(r.const_like(init)))

def _stage(dst:UOp, stride:int, src_fn, rows:int, cols:int, tid:UOp, nt:int, rid:int) -> UOp:
  """Cooperative global -> shared copy of a rows x cols tile, vectorized along cols."""
  vec = next(v for v in (8, 4, 2, 1) if (rows * cols) % (nt * v) == 0 and cols % v == 0)
  r, u = UOp.range(rows * cols // (nt * vec), rid), UOp.range(vec, rid + 1, AxisType.UPCAST)
  flat = (r * nt + tid) * vec + u
  return dst[flat // cols * stride + flat % cols].store(src_fn(flat // cols, flat % cols)).end(r, u)

def cuda_flash_attention(o:UOp, q:UOp, cache:UOp, *, W:int=4, BK:int=64) -> UOp:
  """Causal softmax(q k^T / sqrt(D)) v for B=1 prefill from position 0: q (H, L, D), cache (2, 1, H_KV, n_ctx, D) -> o (L, H * D)."""
  (H, L, D), H_KV, tc = q.shape, cache.shape[2], TC
  N, M, K = tc.dims
  assert isinstance(D, int) and D % K == 0 and D % N == 0 and BK % K == 0 and BK % N == 0
  fa, fb, fc = _Frag(tc, 0), _Frag(tc, 1), _Frag(tc, 2)
  NT, BQ, dt, pmap, SD = W * WARP, W * M, tc.dtype_in, _p_fragment_map(fa, fc, N, K), D + PAD
  rows = sorted({m for m, _ in fc.elems})
  row_of, R, row_masks, scale = [rows.index(m) for m, _ in fc.elems], len(rows), fc.xor_masks("n"), LOG2E / math.sqrt(D)

  blk, h, tid = UOp.special(L // BQ, "gidx0"), UOp.special(H, "gidx1"), UOp.special(NT, "lidx0")
  qb, warp, lane, kh = (L // BQ - 1) - blk, tid // WARP, tid % WARP, h // (H // H_KV)
  (am, ak), (bk, bn), (cm, cn) = fa.lane(lane), fb.lane(lane), fc.lane(lane)
  q0 = qb * BQ + warp * M
  row0 = q0 + cm

  # Q fragments, loaded once per warp
  qr, kq = _reg(D // K * fa.n, 0, dt=dt), UOp.range(D // K, 10)
  qr = qr.after(UOp.group(*[qr[kq * fa.n + i].store(q[h, q0 + am + m, kq * K + ak + k]) for i, (m, k) in enumerate(fa.elems)]).end(kq))
  mreg, lreg, oreg = _reg(R, 1, -math.inf), _reg(R, 2, 0.0), _reg(D // N * fc.n, 3, 0.0)

  kv = UOp.range(((qb + 1) * BQ + BK - 1) // BK, 0)
  Ks = UOp.placeholder((BK * SD,), dt, 0, addrspace=AddrSpace.LOCAL)
  Vs = UOp.placeholder((BK * SD,), dt, 1, addrspace=AddrSpace.LOCAL)
  sk = _stage(Ks, SD, lambda r, c: cache[0, 0, kh, kv * BK + r, c], BK, D, tid, NT, 100)
  sv = _stage(Vs, SD, lambda r, c: cache[1, 0, kh, kv * BK + r, c], BK, D, tid, NT, 110)
  Ks, Vs = Ks.after(sk, sv), Vs.after(sk, sv)

  # S = Q K^T, one m16n8 score tile per N keys
  sreg = _reg(BK // N * fc.n, 4, 0.0, qr, Ks, kv)
  nt, kd = UOp.range(BK // N, 200), UOp.range(D // K, 201)
  acc = _mma([qr[kd * fa.n + i] for i in range(fa.n)], [Ks[(nt * N + bn + n) * SD + kd * K + bk + k] for k, n in fb.elems],
             [sreg.after(kd)[nt * fc.n + e] for e in range(fc.n)])
  sreg = sreg.after(UOp.group(*[sreg[nt * fc.n + e].store(acc[e]) for e in range(fc.n)]).end(kd, nt))
  # online softmax in base 2, one score tile per step; P stays in registers as the A fragments of P @ V
  j, KN = UOp.range(BK // N, 210), K // N
  xs = [(kv * BK + j * N + cn + n > row0 + m).where(UOp.const(-math.inf, dtypes.float), sreg[j * fc.n + e] * scale)
        for e, (m, n) in enumerate(fc.elems)]
  mx = _reg(R, 6, -math.inf, sreg)
  mx = mx.after(UOp.group(*[sreg[j * fc.n + e].store(xs[e]) for e in range(fc.n)],
                          *[mx[r].store(functools.reduce(UOp.maximum, [x for e, x in enumerate(xs) if row_of[e] == r], mx.after(j)[r]))
                            for r in range(R)]).end(j))
  sreg = sreg.after(mx)
  m_old = [mreg.after(kv)[r] for r in range(R)]
  m_new = [m_old[r].maximum(_warp_allreduce(mx[r].load(), row_masks, UOp.maximum)) for r in range(R)]
  alpha = [(m_old[r] - m_new[r]).exp2() for r in range(R)]
  kp = UOp.range(BK // K, 220)
  ps, preg = _reg(R, 7, 0.0, mx), _reg(BK // K * fa.n, 5, dt=dt)
  p = [(sreg[(kp * KN + jj) * fc.n + e] - m_new[row_of[e]]).exp2() for jj, e in pmap]
  p_done = UOp.group(*[preg[kp * fa.n + i].store(x.cast(dt)) for i, x in enumerate(p)],
                     *[ps[r].store(functools.reduce(UOp.__add__, [x for (_, e), x in zip(pmap, p) if row_of[e] == r], ps.after(kp)[r]))
                       for r in range(R)]).end(kp)
  preg, ps = preg.after(p_done), ps.after(p_done)
  l_new = [lreg.after(kv)[r] * alpha[r] + _warp_allreduce(ps[r].load(), row_masks, UOp.__add__) for r in range(R)]

  # O = O * alpha + P @ V
  dr = UOp.range(D // N, 300)
  oreg = oreg.after(UOp.group(*[oreg[dr * fc.n + e].store(oreg.after(kv)[dr * fc.n + e] * alpha[row_of[e]]) for e in range(fc.n)]).end(dr))
  kc, dn = UOp.range(BK // K, 301), UOp.range(D // N, 302)
  acc = _mma([preg[kc * fa.n + i] for i in range(fa.n)], [Vs[(kc * K + bk + k) * SD + dn * N + bn + n] for k, n in fb.elems],
             [oreg.after(kc)[dn * fc.n + e] for e in range(fc.n)])
  pv = UOp.group(*[oreg[dn * fc.n + e].store(acc[e]) for e in range(fc.n)]).end(dn, kc)
  loop = UOp.group(pv, *[mreg[r].store(m_new[r]) for r in range(R)], *[lreg[r].store(l_new[r]) for r in range(R)]).end(kv)

  lreg, oreg, do = lreg.after(loop), oreg.after(loop), UOp.range(D // N, 400)
  out = [o[row0 + m, h * D + do * N + cn + n].store((oreg[do * fc.n + e] / lreg[row_of[e]]).cast(o.dtype)) for e, (m, n) in enumerate(fc.elems)]
  return UOp.group(*out).end(do).sink(arg=KernelInfo(name=f"cuda_flash_attn_w{W}bk{BK}", opts_to_apply=()))
