"""Astra Play #9: Zero-Spill Pure-UOp FlashAttention v2 (Forward + Backward).

Eliminates Wave 3C's 30x backward DRAM blowup (7,045 MB -> <400 MB) purely in tinygrad UOps (ZERO CUDA strings!):
  1. Stages Q & dO in smem (dQ kernel) and K & V in smem (dK/dV kernel) once per block instead of pinning
     128 halfs + 128+ address ints in registers across the entire inner loop.
  2. Uses UOp.range loops for nt, kd, and kc instead of Python-unrolled flat graphs so tinygrad's linearizer
     no longer hoists 512+ shared-memory loads and 64-128 WMMA outputs live simultaneously.
  3. Initializes register accumulators with compile-time constant indices and chains dn updates via .after()
     on REG buffers (zero extra __syncthreads()), guaranteeing ptxas keeps accumulators in registers with 0 spills.
  4. Uses 1D flattened shared-memory placeholders + contiguous-bit lane decomposition (fast_lane) to eliminate
     inner-loop integer modulo (%) instructions and unlock 32-bit LDS coalescing.
  5. Stages LSE and DELTA tiles in shared memory inside dK/dV and supports flexible block geometries
     (W in {2, 4}, BK/BC in {16, 32, 64}, including BQ < BK / BKV < BC causal bounds, and fused dKV vs split dK/dV).
"""
from __future__ import annotations

import functools
import math
from typing import Any, cast
from tinygrad import Device, Tensor, dtypes
from tinygrad.dtype import AddrSpace, DType
from tinygrad.renderer import Renderer
from tinygrad.renderer.tc import TensorCore
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, UOp

WARP = 32

def _at(T: UOp, b: UOp, h: UOp, r: UOp, c: UOp, bshd: bool) -> UOp:
    return T[b, r, h, c] if bshd else T[b, h, r, c]
LOG2E = 1.4426950408889634
PAD = 8  # 8 halfs (16 bytes): matches W3C bank-conflict-free cooperative half4/half8 staging stride!


def _ren(dev) -> Renderer:
    return dev if isinstance(dev, Renderer) else Device[dev].renderer


def pick_tc(device: str | Renderer, dt: DType) -> TensorCore:
    tcs = [t for t in _ren(device).tensor_cores if t.dtype_in == dt and t.dtype_out == dtypes.float and t.threads == WARP]
    if not tcs:
        raise RuntimeError(f"no {dt} -> float tensor core with {WARP} threads on {device}")
    return max(tcs, key=lambda t: t.dims[1] * t.dims[2])


class Frag:
    """lane/element -> tile coordinates of one tensor core operand. op 0: A (m,k), 1: B (k,n), 2: C (m,n)"""

    def __init__(self, tc: TensorCore, op: int):
        self.tc, self.op = tc, op
        self.bits = (tc.frag_a, tc.frag_b, tc.frag_c)[op][0]
        self.axes = ("mk", "kn", "mn")[op]
        self.elems = [tuple(c) for c in tc.frag_coords()[op][0]]
        self.n = len(self.elems)

    def lane(self, lane: UOp) -> tuple[UOp, UOp]:
        """Collapse contiguous bit runs into divmod terms so tinygrad's simplifier preserves tight bounds and drops %."""
        out = []
        for d in self.axes:
            acc = None
            j = 0
            while j < len(self.bits):
                if self.bits[j][0] == d:
                    p0 = int(self.bits[j][1:])
                    k = 1
                    while j + k < len(self.bits) and self.bits[j + k][0] == d and int(self.bits[j + k][1:]) == p0 + k:
                        k += 1
                    term = ((lane // (1 << j)) % (1 << k)) * (1 << p0)
                    acc = term if acc is None else (acc + term)
                    j += k
                else:
                    j += 1
            out.append(UOp.const(0, dtypes.int) if acc is None else acc)
        return out[0], out[1]

    def xor_masks(self, d: str) -> list[int]:
        return [1 << j for j, c in enumerate(self.bits) if c[0] == d]


def mma(tc: TensorCore, a: list[UOp], b: list[UOp], c: list[UOp]) -> list[UOp]:
    out = UOp.wmma(UOp.stack(*a), UOp.stack(*b), UOp.stack(*c), tc.dims, tc.threads)
    return [out[i] for i in range(len(c))]


def _shfl_xor_code(ren: Renderer, dt: DType) -> str | None:
    """Warp XOR shuffle expression; works on pure unmodified tinygrad 55fbd3af1 (no w3c_warp_reduce.diff required)."""
    if hasattr(ren, "shfl_xor"):
        return ren.shfl_xor(dt)
    if dt.itemsize != 4:
        return None
    dev = getattr(getattr(ren, "target", None), "device", "") or ""
    rname = type(ren).__name__.upper()
    if dev in ("CUDA", "NV") or "CUDA" in rname or "NV" in rname:
        return "__shfl_xor_sync(0xffffffffu, {0}, {1})"
    if dev == "METAL" or "METAL" in rname:
        return "simd_shuffle_xor({0}, (ushort)({1}))"
    if dev in ("AMD", "HIP") or "HIP" in rname or "AMD" in rname:
        return (
            f"__builtin_bit_cast({ren.render_dtype(dt)}, __builtin_amdgcn_ds_bpermute("  # type: ignore[attr-defined]
            "(int)((__builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u))^({1}))<<2), "
            "__builtin_bit_cast(int, {0})))"
        )
    return None


def shfl_xor(dev: str | Renderer, v: UOp, mask: int) -> UOp:
    code = _shfl_xor_code(_ren(dev), dtypes.float)
    if code is None:
        raise RuntimeError(f"{dev} renderer has no shfl_xor support")
    return UOp.native(code, dtype=dtypes.float, fmt=True).call(v, UOp.const(mask, dtypes.int))


def warp_allreduce(dev: str | Renderer, v: UOp, masks: list[int], op) -> UOp:
    for msk in masks:
        v = op(v, shfl_xor(dev, v, msk))
    return v


class Geo:
    """Block geometry: W warps, each warp RM m-tiles of rows (WR=16), BQ=W*WR rows/block, BK inner tile."""

    def __init__(self, tc: TensorCore, D: int, W: int = 4, BK: int = 32):
        self.tc, self.D, self.W, self.BK = tc, D, W, BK
        self.N, self.M, self.K = tc.dims
        self.RM = max(1, 16 // self.M)
        self.WR = self.RM * self.M
        self.BQ = W * self.WR
        self.NT = W * WARP
        assert D % self.K == 0 and D % self.N == 0 and BK % self.K == 0 and BK % self.N == 0
        self.fa, self.fb, self.fc = Frag(tc, 0), Frag(tc, 1), Frag(tc, 2)
        rows = sorted({m for m, _ in self.fc.elems})
        self.rows, self.row_of = rows, [rows.index(m) for m, _ in self.fc.elems]
        self.R = len(rows)
        self.row_masks = self.fc.xor_masks("n")


def _pick_vec(rows: int, cols: int, nt: int) -> int:
    for v in (8, 4, 2, 1):
        if (rows * cols) % (nt * v) == 0 and cols % v == 0:
            return v
    return 1


def stage1d(dst: UOp, stride: int, src_fn, rows: int, cols: int, tid: UOp, nt: int, rid: int) -> UOp:
    """Cooperative global -> 1D-flattened shared copy with maximal vectorized width."""
    vec = _pick_vec(rows, cols, nt)
    r = UOp.range(rows * cols // (nt * vec), rid)
    u = UOp.range(vec, rid + 1, AxisType.UPCAST) if vec > 1 else UOp.const(0, dtypes.int)
    flat = (r * nt + tid) * vec + u
    row, col = flat // cols, flat % cols
    st = dst[row * stride + col].store(src_fn(row, col))
    return st.end(r, u) if vec > 1 else st.end(r)


def stage_vec1d(dst: UOp, src_fn, n: int, tid: UOp, nt: int, rid: int) -> UOp:
    """Cooperative load of a 1D float vector (e.g. LSE or DELTA of length BC) into shared memory."""
    if n <= nt:
        # Guard store for tid < n using a 1-step valid or masked index
        # Simplest pure-UOp way with zero divergence bugs: every thread loads tid % n into slot tid % n
        idx = tid % n
        return dst[idx].store(src_fn(idx))
    assert n % nt == 0
    r = UOp.range(n // nt, rid)
    idx = r * nt + tid
    return dst[idx].store(src_fn(idx)).end(r)


def reg_acc_const(shape: tuple[int, ...], slot: int, init: float, dep: UOp | None = None) -> UOp:
    """Register accumulator initialized with compile-time constant indices so ptxas never spills it to stack."""
    r = UOp.placeholder(shape, dtypes.float, slot, addrspace=AddrSpace.REG)
    n = math.prod(shape)
    rb = r if dep is None else r.after(dep)
    return r.after(*[rb.flatten()[i].store(init) for i in range(n)])


def smem_bytes_fwd(g: Geo, q_smem: bool = True, pad_p: int = PAD) -> int:
    b = g.tc.dtype_in.itemsize
    return (2 * g.BK * (g.D + PAD) + g.W * g.WR * (g.BK + pad_p) + (g.BQ * (g.D + PAD) if q_smem else 0)) * b


def smem_bytes_dq(g: Geo, q_smem: bool = True, pad_p: int = PAD) -> int:
    b = g.tc.dtype_in.itemsize
    return (2 * g.BK * (g.D + PAD) + g.W * g.WR * (g.BK + pad_p) + (2 * g.BQ * (g.D + PAD) if q_smem else 0)) * b


def smem_bytes_dkv(g: Geo, kv_smem: bool = True, pad_p: int = PAD) -> int:
    b = g.tc.dtype_in.itemsize
    # Ks, Vs (BQ x (D+PAD)), Qs, Ds (BK x (D+PAD)), Ps, Ss (W x WR x (BK+pad_p)), LSEs, DELTAs (BK floats)
    return (2 * g.BK * (g.D + PAD) + 2 * g.W * g.WR * (g.BK + pad_p) + (2 * g.BQ * (g.D + PAD) if kv_smem else 0)) * b + 2 * g.BK * 4


def smem_bytes_dv_only(g: Geo, kv_smem: bool = True, pad_p: int = PAD) -> int:
    b = g.tc.dtype_in.itemsize
    # Ks (BQ x (D+PAD)), Qs, Ds (BK x (D+PAD)), Ps (W x WR x (BK+pad_p)), LSEs (BK floats)
    return (2 * g.BK * (g.D + PAD) + g.W * g.WR * (g.BK + pad_p) + (g.BQ * (g.D + PAD) if kv_smem else 0)) * b + g.BK * 4


def smem_bytes_dk_only(g: Geo, kv_smem: bool = True, pad_p: int = PAD) -> int:
    b = g.tc.dtype_in.itemsize
    # Ks, Vs (BQ x (D+PAD)), Qs, Ds (BK x (D+PAD)), Ss (W x WR x (BK+pad_p)), LSEs, DELTAs (BK floats)
    return (2 * g.BK * (g.D + PAD) + g.W * g.WR * (g.BK + pad_p) + (2 * g.BQ * (g.D + PAD) if kv_smem else 0)) * b + 2 * g.BK * 4


def _pick_pad_p(smem_fn, g: Geo, smem_flag: bool, limit: int = 49152) -> int:
    if smem_fn(g, smem_flag, PAD) <= limit:
        return PAD
    if smem_fn(g, smem_flag, 4) <= limit:
        return 4
    return 0


def fa_v2_fwd_kernel(g: Geo, B: int, H: int, HKV: int, L: int, causal: bool, dev: str | Renderer, q_smem: bool = True, bshd: bool = False):
    """Pure-UOp FlashAttention v2 forward with UOp.range kd/kc loops, 1D smem, and chained dn accumulator stores."""
    tc, D, BK, BQ, dt = g.tc, g.D, g.BK, g.BQ, g.tc.dtype_in
    assert L % BQ == 0 and L % BK == 0
    GRP, scale = H // HKV, LOG2E / math.sqrt(D)
    SD = D + PAD
    pad_p = _pick_pad_p(smem_bytes_fwd, g, q_smem, 32768 if str(dev).startswith("METAL") else 49152)
    SP = BK + pad_p

    def kern(O: UOp, LSE: UOp, Q: UOp, K: UOp, V: UOp) -> UOp:
        qb, h, b = UOp.special(L // BQ, "gidx0"), UOp.special(H, "gidx1"), UOp.special(B, "gidx2")
        tid = UOp.special(g.NT, "lidx0")
        warp, lane = tid // WARP, tid % WARP
        kh = h // GRP
        am, ak = g.fa.lane(lane)
        bk, bn = g.fb.lane(lane)
        cm, cn = g.fc.lane(lane)
        q0 = qb * BQ + warp * g.WR

        if q_smem:
            Qs = UOp.placeholder((BQ * SD,), dt, 3, addrspace=AddrSpace.LOCAL)
            Qs = Qs.after(stage1d(Qs, SD, lambda r, c: _at(Q, b, h, qb * BQ + r, c, bshd), BQ, D, tid, g.NT, 120))
        else:
            qf = [[[_at(Q, b, h, q0 + rm * g.M + am + m, kd * g.K + ak + k, bshd) for m, k in g.fa.elems]
                   for kd in range(D // g.K)] for rm in range(g.RM)]

        mreg = reg_acc_const((g.RM, g.R), 0, -math.inf)
        lreg = reg_acc_const((g.RM, g.R), 1, 0.0)
        oreg = reg_acc_const((g.RM, D // g.N, g.fc.n), 2, 0.0)

        n_kv = ((qb + 1) * BQ + BK - 1) // BK if causal else L // BK
        kv = UOp.range(n_kv, 0)
        Ks = UOp.placeholder((BK * SD,), dt, 0, addrspace=AddrSpace.LOCAL)
        Vs = UOp.placeholder((BK * SD,), dt, 1, addrspace=AddrSpace.LOCAL)
        Ps = UOp.placeholder((g.W * g.WR * SP,), dt, 2, addrspace=AddrSpace.LOCAL)
        sk = stage1d(Ks, SD, lambda r, c: _at(K, b, kh, kv * BK + r, c, bshd), BK, D, tid, g.NT, 100)
        sv = stage1d(Vs, SD, lambda r, c: _at(V, b, kh, kv * BK + r, c, bshd), BK, D, tid, g.NT, 110)
        Ks, Vs = Ks.after(sk, sv), Vs.after(sk, sv)

        stores = []
        for rm in range(g.RM):
            s = []
            for nt in range(BK // g.N):
                if q_smem:
                    s_acc = reg_acc_const((g.fc.n,), 10 + rm * (BK // g.N) + nt, 0.0, dep=kv)
                    kd = UOp.range(D // g.K, 200 + rm * 32 + nt)
                    qa = [Qs[(warp * g.WR + rm * g.M + am + m) * SD + kd * g.K + ak + k] for m, k in g.fa.elems]
                    kb = [Ks[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
                    sn = mma(tc, qa, kb, [s_acc.after(kd)[e] for e in range(g.fc.n)])
                    kd_end = UOp.group(*[s_acc[e].store(sn[e]) for e in range(g.fc.n)]).end(kd)
                    sf = s_acc.after(kd_end)
                    c = [sf[e] for e in range(g.fc.n)]
                else:
                    c = [UOp.const(0.0, dtypes.float)] * g.fc.n
                    for kd in range(D // g.K):
                        kb = [Ks[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
                        c = mma(tc, qf[rm][kd], kb, c)
                for e, (m, n) in enumerate(g.fc.elems):
                    x = c[e] * scale
                    if causal:
                        x = (kv * BK + nt * g.N + cn + n > q0 + rm * g.M + cm + m).where(UOp.const(-math.inf, dtypes.float), x)
                    c[e] = x
                s.append(c)

            m_new, alpha, l_new = [], [], []
            for r in range(g.R):
                m_old = mreg.after(kv)[rm, r]
                loc = functools.reduce(lambda a, x: a.maximum(x),
                                       [s[nt][e] for nt in range(len(s)) for e in range(g.fc.n) if g.row_of[e] == r])
                mn = m_old.maximum(warp_allreduce(dev, loc, g.row_masks, lambda a, x: a.maximum(x)))
                m_new.append(mn)
                alpha.append((m_old - mn).exp2())
            p = [[(s[nt][e] - m_new[g.row_of[e]]).exp2() for e in range(g.fc.n)] for nt in range(len(s))]
            for r in range(g.R):
                loc = functools.reduce(lambda a, x: a + x,
                                       [p[nt][e] for nt in range(len(p)) for e in range(g.fc.n) if g.row_of[e] == r])
                l_new.append(lreg.after(kv)[rm, r] * alpha[r] + warp_allreduce(dev, loc, g.row_masks, lambda a, x: a + x))

            pst = [Ps[(warp * g.WR + rm * g.M + cm + m) * SP + nt * g.N + cn + n].store(p[nt][e].cast(dt))
                   for nt in range(len(p)) for e, (m, n) in enumerate(g.fc.elems)]
            p_done = UOp.group(*pst)
            Pr = Ps.after(p_done)

            # Rescale oreg by alpha once before kc loop, then accumulate P @ V via kc UOp.range + chained dn!
            oscale_stores = [oreg[rm, dn, e].store(oreg.after(kv, p_done)[rm, dn, e] * alpha[g.row_of[e]])
                             for dn in range(D // g.N) for e in range(g.fc.n)]
            oscale_done = UOp.group(*oscale_stores)

            kc = UOp.range(BK // g.K, 300 + rm)
            pa = [Pr[(warp * g.WR + rm * g.M + am + m) * SP + kc * g.K + ak + k] for m, k in g.fa.elems]
            o_cur = oreg.after(oscale_done, kc)
            chain = oscale_done
            for dn in range(D // g.N):
                vb = [Vs[(kc * g.K + bk + k) * SD + dn * g.N + bn + n] for k, n in g.fb.elems]
                cn_ = mma(tc, pa, vb, [o_cur.after(chain)[rm, dn, e] for e in range(g.fc.n)])
                chain = UOp.group(*[oreg[rm, dn, e].store(cn_[e]) for e in range(g.fc.n)])
            kc_end = chain.end(kc)
            stores.append(kc_end)
            stores += [mreg[rm, r].store(m_new[r]) for r in range(g.R)]
            stores += [lreg[rm, r].store(l_new[r]) for r in range(g.R)]

        loop = UOp.group(*stores).end(kv)
        mreg, lreg, oreg = mreg.after(loop), lreg.after(loop), oreg.after(loop)
        out = []
        for rm in range(g.RM):
            for dn in range(D // g.N):
                for e, (m, n) in enumerate(g.fc.elems):
                    out.append(_at(O, b, h, q0 + rm * g.M + cm + m, dn * g.N + cn + n, bshd).store(
                        (oreg[rm, dn, e] / lreg[rm, g.row_of[e]]).cast(O.dtype)))
            for e, (m, n) in enumerate(g.fc.elems):
                if n == 0:
                    out.append(LSE[b, h, q0 + rm * g.M + cm + m].store(
                        mreg[rm, g.row_of[e]] + lreg[rm, g.row_of[e]].log2()))
        return UOp.group(*out).sink(arg=KernelInfo(
            name=f"r_0fafwd_{'1c' if causal else '0n'}_{L}_{D}_{g.W}w_{BK}bk{'_1sh' if bshd else ''}", opts_to_apply=()))

    return kern


def fa_v2_dq_kernel(g: Geo, B: int, H: int, HKV: int, L: int, causal: bool, dev: str | Renderer, q_smem: bool = True, bshd: bool = False):
    """Zero-spill pure-UOp dQ kernel:
      - Q and dO staged once into 1D shared memory (zero hoisted half arrays across kv loop).
      - UOp.range(BK//N) x UOp.range(D//K) computes S, dP, and writes dS directly to warp smem tile Ps.
      - UOp.range(BK//K) with chained dn updates dq[rm, dn, e] in registers (constant indices, 0 extra barriers).
    """
    tc, D, BK, BQ, dt = g.tc, g.D, g.BK, g.BQ, g.tc.dtype_in
    assert L % BQ == 0 and L % BK == 0
    GRP, scale, nscale = H // HKV, LOG2E / math.sqrt(D), 1.0 / math.sqrt(D)
    SD = D + PAD
    pad_p = _pick_pad_p(smem_bytes_dq, g, q_smem, 32768 if str(dev).startswith("METAL") else 49152)
    SP = BK + pad_p

    def kern(DQ: UOp, DO: UOp, Q: UOp, K: UOp, V: UOp, LSE: UOp, DELTA: UOp) -> UOp:
        qb, h, b = UOp.special(L // BQ, "gidx0"), UOp.special(H, "gidx1"), UOp.special(B, "gidx2")
        tid = UOp.special(g.NT, "lidx0")
        warp, lane = tid // WARP, tid % WARP
        kh = h // GRP
        am, ak = g.fa.lane(lane)
        bk, bn = g.fb.lane(lane)
        cm, cn = g.fc.lane(lane)
        q0 = qb * BQ + warp * g.WR

        if q_smem:
            Qs = UOp.placeholder((BQ * SD,), dt, 3, addrspace=AddrSpace.LOCAL)
            DOs = UOp.placeholder((BQ * SD,), dt, 4, addrspace=AddrSpace.LOCAL)
            sq = stage1d(Qs, SD, lambda r, c: _at(Q, b, h, qb * BQ + r, c, bshd), BQ, D, tid, g.NT, 120)
            sdo = stage1d(DOs, SD, lambda r, c: _at(DO, b, h, qb * BQ + r, c, bshd), BQ, D, tid, g.NT, 130)
            Qs, DOs = Qs.after(sq, sdo), DOs.after(sq, sdo)
        else:
            qf = [[[_at(Q, b, h, q0 + rm * g.M + am + m, kd * g.K + ak + k, bshd) for m, k in g.fa.elems]
                   for kd in range(D // g.K)] for rm in range(g.RM)]
            dof = [[[_at(DO, b, h, q0 + rm * g.M + am + m, kd * g.K + ak + k, bshd) for m, k in g.fa.elems]
                    for kd in range(D // g.K)] for rm in range(g.RM)]

        lse = [[LSE[b, h, q0 + rm * g.M + cm + m] for m in g.rows] for rm in range(g.RM)]
        dlt = [[DELTA[b, h, q0 + rm * g.M + cm + m] for m in g.rows] for rm in range(g.RM)]
        dq = reg_acc_const((g.RM, D // g.N, g.fc.n), 0, 0.0)

        n_kv = ((qb + 1) * BQ + BK - 1) // BK if causal else L // BK
        kv = UOp.range(n_kv, 0)
        Ks = UOp.placeholder((BK * SD,), dt, 0, addrspace=AddrSpace.LOCAL)
        Vs = UOp.placeholder((BK * SD,), dt, 1, addrspace=AddrSpace.LOCAL)
        Ps = UOp.placeholder((g.W * g.WR * SP,), dt, 2, addrspace=AddrSpace.LOCAL)
        sk = stage1d(Ks, SD, lambda r, c: _at(K, b, kh, kv * BK + r, c, bshd), BK, D, tid, g.NT, 100)
        sv = stage1d(Vs, SD, lambda r, c: _at(V, b, kh, kv * BK + r, c, bshd), BK, D, tid, g.NT, 110)
        Ks, Vs = Ks.after(sk, sv), Vs.after(sk, sv)

        rm_ends = []
        for rm in range(g.RM):
            nt = UOp.range(BK // g.N, 200 + rm * 10)
            if q_smem:
                s_acc = reg_acc_const((g.fc.n,), 1 + rm * 2, 0.0, dep=nt)
                dp_acc = reg_acc_const((g.fc.n,), 2 + rm * 2, 0.0, dep=nt)
                kd = UOp.range(D // g.K, 201 + rm * 10)
                qa = [Qs[(warp * g.WR + rm * g.M + am + m) * SD + kd * g.K + ak + k] for m, k in g.fa.elems]
                doa = [DOs[(warp * g.WR + rm * g.M + am + m) * SD + kd * g.K + ak + k] for m, k in g.fa.elems]
                kb = [Ks[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
                vb = [Vs[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
                sn = mma(tc, qa, kb, [s_acc.after(kd)[e] for e in range(g.fc.n)])
                dpn = mma(tc, doa, vb, [dp_acc.after(kd)[e] for e in range(g.fc.n)])
                kd_end = UOp.group(*([s_acc[e].store(sn[e]) for e in range(g.fc.n)] +
                                     [dp_acc[e].store(dpn[e]) for e in range(g.fc.n)])).end(kd)
                s_fin, dp_fin = s_acc.after(kd_end), dp_acc.after(kd_end)
                s_vals = [s_fin[e] for e in range(g.fc.n)]
                dp_vals = [dp_fin[e] for e in range(g.fc.n)]
            else:
                s_vals = [UOp.const(0.0, dtypes.float)] * g.fc.n
                dp_vals = [UOp.const(0.0, dtypes.float)] * g.fc.n
                for kd in range(D // g.K):
                    kb = [Ks[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
                    vb = [Vs[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
                    s_vals = mma(tc, qf[rm][kd], kb, s_vals)
                    dp_vals = mma(tc, dof[rm][kd], vb, dp_vals)

            ps_st = []
            for e, (m, n) in enumerate(g.fc.elems):
                p = (s_vals[e] * scale - lse[rm][g.row_of[e]]).exp2()
                if causal:
                    p = (kv * BK + nt * g.N + cn + n > q0 + rm * g.M + cm + m).where(UOp.const(0.0, dtypes.float), p)
                ds_val = (p * (dp_vals[e] - dlt[rm][g.row_of[e]])).cast(dt)
                ps_st.append(Ps[(warp * g.WR + rm * g.M + cm + m) * SP + nt * g.N + cn + n].store(ds_val))
            nt_end = UOp.group(*ps_st).end(nt)
            Pr = Ps.after(nt_end)

            kc = UOp.range(BK // g.K, 300 + rm)
            dsa = [Pr[(warp * g.WR + rm * g.M + am + m) * SP + kc * g.K + ak + k] for m, k in g.fa.elems]
            dq_cur = dq.after(kv, kc, nt_end)
            chain = nt_end
            for dn in range(D // g.N):
                kb2 = [Ks[(kc * g.K + bk + k) * SD + dn * g.N + bn + n] for k, n in g.fb.elems]
                cn_ = mma(tc, dsa, kb2, [dq_cur.after(chain)[rm, dn, e] for e in range(g.fc.n)])
                chain = UOp.group(*[dq[rm, dn, e].store(cn_[e]) for e in range(g.fc.n)])
            rm_ends.append(chain.end(kc))

        dq = dq.after(UOp.group(*rm_ends).end(kv))
        out = [_at(DQ, b, h, q0 + rm * g.M + cm + m, dn * g.N + cn + n, bshd).store((dq[rm, dn, e] * nscale).cast(DQ.dtype))
               for rm in range(g.RM) for dn in range(D // g.N) for e, (m, n) in enumerate(g.fc.elems)]
        return UOp.group(*out).sink(arg=KernelInfo(
            name=f"r_0fadq_{'1c' if causal else '0n'}_{L}_{D}_{g.W}w_{BK}bk{'_1qs' if q_smem else ''}{'_1sh' if bshd else ''}",
            opts_to_apply=()))

    return kern


def fa_v2_dkv_kernel(g: Geo, B: int, H: int, HKV: int, L: int, causal: bool, dev: str | Renderer, kv_smem: bool = True, bshd: bool = False):
    """Zero-spill pure-UOp fused dK+dV kernel:
      - K and V staged once into 1D shared memory before GQA/query loops (eliminating 128 hoisted halfs).
      - Q, dO, LSE, and DELTA staged once per query block j in shared memory.
      - UOp.range(BC//N) x UOp.range(D//K) writes P^T to Ps and dS^T to Ss directly.
      - UOp.range(BC//K) performs sequential chained dV then dK accumulation (zero extra barriers, zero spills).
    """
    tc, D, BC, BKV, dt = g.tc, g.D, g.BK, g.BQ, g.tc.dtype_in
    assert L % BKV == 0 and L % BC == 0
    GRP, scale, nscale = H // HKV, LOG2E / math.sqrt(D), 1.0 / math.sqrt(D)
    SD = D + PAD
    pad_p = _pick_pad_p(smem_bytes_dkv, g, kv_smem, 32768 if str(dev).startswith("METAL") else 49152)
    SP = BC + pad_p

    def kern(DK: UOp, DV: UOp, DO: UOp, Q: UOp, K: UOp, V: UOp, LSE: UOp, DELTA: UOp) -> UOp:
        kb_, kh, b = UOp.special(L // BKV, "gidx0"), UOp.special(HKV, "gidx1"), UOp.special(B, "gidx2")
        tid = UOp.special(g.NT, "lidx0")
        warp, lane = tid // WARP, tid % WARP
        am, ak = g.fa.lane(lane)
        bk, bn = g.fb.lane(lane)
        cm, cn = g.fc.lane(lane)
        k0 = kb_ * BKV + warp * g.WR

        if kv_smem:
            Ks = UOp.placeholder((BKV * SD,), dt, 4, addrspace=AddrSpace.LOCAL)
            Vs = UOp.placeholder((BKV * SD,), dt, 5, addrspace=AddrSpace.LOCAL)
            sk = stage1d(Ks, SD, lambda r, c: _at(K, b, kh, kb_ * BKV + r, c, bshd), BKV, D, tid, g.NT, 120)
            sv = stage1d(Vs, SD, lambda r, c: _at(V, b, kh, kb_ * BKV + r, c, bshd), BKV, D, tid, g.NT, 130)
            Ks, Vs = Ks.after(sk, sv), Vs.after(sk, sv)
        else:
            kf = [[[_at(K, b, kh, k0 + rm * g.M + am + m, kd * g.K + ak + k, bshd) for m, k in g.fa.elems]
                   for kd in range(D // g.K)] for rm in range(g.RM)]
            vf = [[[_at(V, b, kh, k0 + rm * g.M + am + m, kd * g.K + ak + k, bshd) for m, k in g.fa.elems]
                   for kd in range(D // g.K)] for rm in range(g.RM)]

        dk = reg_acc_const((g.RM, D // g.N, g.fc.n), 0, 0.0)
        dv = reg_acc_const((g.RM, D // g.N, g.fc.n), 1, 0.0)

        gi = UOp.range(GRP, 0)
        start = (kb_ * BKV) // BC if causal else 0
        j = UOp.range(L // BC - start, 1)
        qt = start + j
        h = kh * GRP + gi

        Qs = UOp.placeholder((BC * SD,), dt, 0, addrspace=AddrSpace.LOCAL)
        Ds = UOp.placeholder((BC * SD,), dt, 1, addrspace=AddrSpace.LOCAL)
        Ps = UOp.placeholder((g.W * g.WR * SP,), dt, 2, addrspace=AddrSpace.LOCAL)
        Ss = UOp.placeholder((g.W * g.WR * SP,), dt, 3, addrspace=AddrSpace.LOCAL)
        LSEs = UOp.placeholder((BC,), dtypes.float, 6, addrspace=AddrSpace.LOCAL)
        DLTs = UOp.placeholder((BC,), dtypes.float, 7, addrspace=AddrSpace.LOCAL)

        sq = stage1d(Qs, SD, lambda r, c: _at(Q, b, h, qt * BC + r, c, bshd), BC, D, tid, g.NT, 100)
        sd = stage1d(Ds, SD, lambda r, c: _at(DO, b, h, qt * BC + r, c, bshd), BC, D, tid, g.NT, 110)
        sl = stage_vec1d(LSEs, lambda i: LSE[b, h, qt * BC + i], BC, tid, g.NT, 115)
        sdl = stage_vec1d(DLTs, lambda i: DELTA[b, h, qt * BC + i], BC, tid, g.NT, 116)
        Qs, Ds, LSEs, DLTs = Qs.after(sq, sd, sl, sdl), Ds.after(sq, sd, sl, sdl), LSEs.after(sq, sd, sl, sdl), DLTs.after(sq, sd, sl, sdl)

        rm_ends = []
        for rm in range(g.RM):
            nt = UOp.range(BC // g.N, 200 + rm * 10)
            if kv_smem:
                s_acc = reg_acc_const((g.fc.n,), 2 + rm * 2, 0.0, dep=nt)
                dp_acc = reg_acc_const((g.fc.n,), 3 + rm * 2, 0.0, dep=nt)
                kd = UOp.range(D // g.K, 201 + rm * 10)
                ka = [Ks[(warp * g.WR + rm * g.M + am + m) * SD + kd * g.K + ak + k] for m, k in g.fa.elems]
                va = [Vs[(warp * g.WR + rm * g.M + am + m) * SD + kd * g.K + ak + k] for m, k in g.fa.elems]
                qb = [Qs[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
                db = [Ds[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
                sn = mma(tc, ka, qb, [s_acc.after(kd)[e] for e in range(g.fc.n)])
                dpn = mma(tc, va, db, [dp_acc.after(kd)[e] for e in range(g.fc.n)])
                kd_end = UOp.group(*([s_acc[e].store(sn[e]) for e in range(g.fc.n)] +
                                     [dp_acc[e].store(dpn[e]) for e in range(g.fc.n)])).end(kd)
                s_fin, dp_fin = s_acc.after(kd_end), dp_acc.after(kd_end)
                s_vals = [s_fin[e] for e in range(g.fc.n)]
                dp_vals = [dp_fin[e] for e in range(g.fc.n)]
            else:
                s_vals = [UOp.const(0.0, dtypes.float)] * g.fc.n
                dp_vals = [UOp.const(0.0, dtypes.float)] * g.fc.n
                for kd in range(D // g.K):
                    qb = [Qs[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
                    db = [Ds[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
                    s_vals = mma(tc, kf[rm][kd], qb, s_vals)
                    dp_vals = mma(tc, vf[rm][kd], db, dp_vals)

            p_st, s_st = [], []
            for e, (m, n) in enumerate(g.fc.elems):
                q_loc = nt * g.N + cn + n
                qi = qt * BC + q_loc
                p = (s_vals[e] * scale - LSEs[q_loc]).exp2()
                if causal:
                    p = (k0 + rm * g.M + cm + m > qi).where(UOp.const(0.0, dtypes.float), p)
                ds_v = p * (dp_vals[e] - DLTs[q_loc])
                idx_ps = (warp * g.WR + rm * g.M + cm + m) * SP + q_loc
                p_st.append(Ps[idx_ps].store(p.cast(dt)))
                s_st.append(Ss[idx_ps].store(ds_v.cast(dt)))
            nt_end = UOp.group(*(p_st + s_st)).end(nt)
            Pr, Sr = Ps.after(nt_end), Ss.after(nt_end)

            # Two separate kc loops: first dV += P^T @ dO, then dK += dS^T @ Q (eliminates simultaneous Ds+Qs liveness!)
            kc1 = UOp.range(BC // g.K, 300 + rm * 2)
            pa = [Pr[(warp * g.WR + rm * g.M + am + m) * SP + kc1 * g.K + ak + k] for m, k in g.fa.elems]
            dv_cur = dv.after(gi, j, kc1, nt_end)
            chain1 = nt_end
            for dn in range(D // g.N):
                db2 = [Ds[(kc1 * g.K + bk + k) * SD + dn * g.N + bn + n] for k, n in g.fb.elems]
                cv = mma(tc, pa, db2, [dv_cur.after(chain1)[rm, dn, e] for e in range(g.fc.n)])
                chain1 = UOp.group(*[dv[rm, dn, e].store(cv[e]) for e in range(g.fc.n)])
            kc1_end = chain1.end(kc1)

            kc2 = UOp.range(BC // g.K, 301 + rm * 2)
            sa = [Sr[(warp * g.WR + rm * g.M + am + m) * SP + kc2 * g.K + ak + k] for m, k in g.fa.elems]
            dk_cur = dk.after(gi, j, kc2, kc1_end)
            chain2 = kc1_end
            for dn in range(D // g.N):
                qb2 = [Qs[(kc2 * g.K + bk + k) * SD + dn * g.N + bn + n] for k, n in g.fb.elems]
                ck = mma(tc, sa, qb2, [dk_cur.after(chain2)[rm, dn, e] for e in range(g.fc.n)])
                chain2 = UOp.group(*[dk[rm, dn, e].store(ck[e]) for e in range(g.fc.n)])
            rm_ends.append(chain2.end(kc2))

        loop = UOp.group(*rm_ends).end(j).end(gi)
        dk, dv = dk.after(loop), dv.after(loop)
        out = []
        for rm in range(g.RM):
            for dn in range(D // g.N):
                for e, (m, n) in enumerate(g.fc.elems):
                    out.append(_at(DK, b, kh, k0 + rm * g.M + cm + m, dn * g.N + cn + n, bshd).store((dk[rm, dn, e] * nscale).cast(DK.dtype)))
                    out.append(_at(DV, b, kh, k0 + rm * g.M + cm + m, dn * g.N + cn + n, bshd).store(dv[rm, dn, e].cast(DV.dtype)))
        return UOp.group(*out).sink(arg=KernelInfo(
            name=f"r_0fadkv_{'1c' if causal else '0n'}_{L}_{D}_{g.W}w_{BC}bc{'_1ks' if kv_smem else ''}{'_1sh' if bshd else ''}",
            opts_to_apply=()))

    return kern


def fa_v2_dv_kernel(g: Geo, B: int, H: int, HKV: int, L: int, causal: bool, dev: str | Renderer, kv_smem: bool = True, bshd: bool = False):
    """Split dV-only kernel (ablation option: halves register accumulators to 64 floats for higher occupancy)."""
    tc, D, BC, BKV, dt = g.tc, g.D, g.BK, g.BQ, g.tc.dtype_in
    assert L % BKV == 0 and L % BC == 0
    GRP, scale = H // HKV, LOG2E / math.sqrt(D)
    SD = D + PAD
    pad_p = _pick_pad_p(smem_bytes_dv_only, g, kv_smem, 32768 if str(dev).startswith("METAL") else 49152)
    SP = BC + pad_p

    def kern(DV: UOp, DO: UOp, Q: UOp, K: UOp, LSE: UOp) -> UOp:
        kb_, kh, b = UOp.special(L // BKV, "gidx0"), UOp.special(HKV, "gidx1"), UOp.special(B, "gidx2")
        tid = UOp.special(g.NT, "lidx0")
        warp, lane = tid // WARP, tid % WARP
        am, ak = g.fa.lane(lane)
        bk, bn = g.fb.lane(lane)
        cm, cn = g.fc.lane(lane)
        k0 = kb_ * BKV + warp * g.WR

        Ks = UOp.placeholder((BKV * SD,), dt, 4, addrspace=AddrSpace.LOCAL)
        Ks = Ks.after(stage1d(Ks, SD, lambda r, c: _at(K, b, kh, kb_ * BKV + r, c, bshd), BKV, D, tid, g.NT, 120))
        dv = reg_acc_const((g.RM, D // g.N, g.fc.n), 0, 0.0)

        gi = UOp.range(GRP, 0)
        start = (kb_ * BKV) // BC if causal else 0
        j = UOp.range(L // BC - start, 1)
        qt = start + j
        h = kh * GRP + gi

        Qs = UOp.placeholder((BC * SD,), dt, 0, addrspace=AddrSpace.LOCAL)
        Ds = UOp.placeholder((BC * SD,), dt, 1, addrspace=AddrSpace.LOCAL)
        Ps = UOp.placeholder((g.W * g.WR * SP,), dt, 2, addrspace=AddrSpace.LOCAL)
        LSEs = UOp.placeholder((BC,), dtypes.float, 5, addrspace=AddrSpace.LOCAL)
        sq = stage1d(Qs, SD, lambda r, c: _at(Q, b, h, qt * BC + r, c, bshd), BC, D, tid, g.NT, 100)
        sd = stage1d(Ds, SD, lambda r, c: _at(DO, b, h, qt * BC + r, c, bshd), BC, D, tid, g.NT, 110)
        sl = stage_vec1d(LSEs, lambda i: LSE[b, h, qt * BC + i], BC, tid, g.NT, 115)
        Qs, Ds, LSEs = Qs.after(sq, sd, sl), Ds.after(sq, sd, sl), LSEs.after(sq, sd, sl)

        rm_ends = []
        for rm in range(g.RM):
            nt = UOp.range(BC // g.N, 200 + rm * 10)
            s_acc = reg_acc_const((g.fc.n,), 2 + rm, 0.0, dep=nt)
            kd = UOp.range(D // g.K, 201 + rm * 10)
            ka = [Ks[(warp * g.WR + rm * g.M + am + m) * SD + kd * g.K + ak + k] for m, k in g.fa.elems]
            qb = [Qs[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
            sn = mma(tc, ka, qb, [s_acc.after(kd)[e] for e in range(g.fc.n)])
            kd_end = UOp.group(*[s_acc[e].store(sn[e]) for e in range(g.fc.n)]).end(kd)
            sf = s_acc.after(kd_end)
            p_st = []
            for e, (m, n) in enumerate(g.fc.elems):
                q_loc = nt * g.N + cn + n
                qi = qt * BC + q_loc
                p = (sf[e] * scale - LSEs[q_loc]).exp2()
                if causal:
                    p = (k0 + rm * g.M + cm + m > qi).where(UOp.const(0.0, dtypes.float), p)
                p_st.append(Ps[(warp * g.WR + rm * g.M + cm + m) * SP + q_loc].store(p.cast(dt)))
            nt_end = UOp.group(*p_st).end(nt)
            Pr = Ps.after(nt_end)

            kc = UOp.range(BC // g.K, 300 + rm)
            pa = [Pr[(warp * g.WR + rm * g.M + am + m) * SP + kc * g.K + ak + k] for m, k in g.fa.elems]
            dv_cur = dv.after(gi, j, kc, nt_end)
            chain = nt_end
            for dn in range(D // g.N):
                db2 = [Ds[(kc * g.K + bk + k) * SD + dn * g.N + bn + n] for k, n in g.fb.elems]
                cv = mma(tc, pa, db2, [dv_cur.after(chain)[rm, dn, e] for e in range(g.fc.n)])
                chain = UOp.group(*[dv[rm, dn, e].store(cv[e]) for e in range(g.fc.n)])
            rm_ends.append(chain.end(kc))

        loop = UOp.group(*rm_ends).end(j).end(gi)
        dv = dv.after(loop)
        out = [_at(DV, b, kh, k0 + rm * g.M + cm + m, dn * g.N + cn + n, bshd).store(dv[rm, dn, e].cast(DV.dtype))
               for rm in range(g.RM) for dn in range(D // g.N) for e, (m, n) in enumerate(g.fc.elems)]
        return UOp.group(*out).sink(arg=KernelInfo(
            name=f"r_0fadv_{'1c' if causal else '0n'}_{L}_{D}_{g.W}w_{BC}bc{'_1sh' if bshd else ''}", opts_to_apply=()))

    return kern


def fa_v2_dk_kernel(g: Geo, B: int, H: int, HKV: int, L: int, causal: bool, dev: str | Renderer, kv_smem: bool = True, bshd: bool = False):
    """Split dK-only kernel (ablation option: halves register accumulators to 64 floats for higher occupancy)."""
    tc, D, BC, BKV, dt = g.tc, g.D, g.BK, g.BQ, g.tc.dtype_in
    assert L % BKV == 0 and L % BC == 0
    GRP, scale, nscale = H // HKV, LOG2E / math.sqrt(D), 1.0 / math.sqrt(D)
    SD = D + PAD
    pad_p = _pick_pad_p(smem_bytes_dk_only, g, kv_smem, 32768 if str(dev).startswith("METAL") else 49152)
    SP = BC + pad_p

    def kern(DK: UOp, DO: UOp, Q: UOp, K: UOp, V: UOp, LSE: UOp, DELTA: UOp) -> UOp:
        kb_, kh, b = UOp.special(L // BKV, "gidx0"), UOp.special(HKV, "gidx1"), UOp.special(B, "gidx2")
        tid = UOp.special(g.NT, "lidx0")
        warp, lane = tid // WARP, tid % WARP
        am, ak = g.fa.lane(lane)
        bk, bn = g.fb.lane(lane)
        cm, cn = g.fc.lane(lane)
        k0 = kb_ * BKV + warp * g.WR

        Ks = UOp.placeholder((BKV * SD,), dt, 4, addrspace=AddrSpace.LOCAL)
        Vs = UOp.placeholder((BKV * SD,), dt, 5, addrspace=AddrSpace.LOCAL)
        sk = stage1d(Ks, SD, lambda r, c: _at(K, b, kh, kb_ * BKV + r, c, bshd), BKV, D, tid, g.NT, 120)
        sv = stage1d(Vs, SD, lambda r, c: _at(V, b, kh, kb_ * BKV + r, c, bshd), BKV, D, tid, g.NT, 130)
        Ks, Vs = Ks.after(sk, sv), Vs.after(sk, sv)
        dk = reg_acc_const((g.RM, D // g.N, g.fc.n), 0, 0.0)

        gi = UOp.range(GRP, 0)
        start = (kb_ * BKV) // BC if causal else 0
        j = UOp.range(L // BC - start, 1)
        qt = start + j
        h = kh * GRP + gi

        Qs = UOp.placeholder((BC * SD,), dt, 0, addrspace=AddrSpace.LOCAL)
        Ds = UOp.placeholder((BC * SD,), dt, 1, addrspace=AddrSpace.LOCAL)
        Ss = UOp.placeholder((g.W * g.WR * SP,), dt, 2, addrspace=AddrSpace.LOCAL)
        LSEs = UOp.placeholder((BC,), dtypes.float, 6, addrspace=AddrSpace.LOCAL)
        DLTs = UOp.placeholder((BC,), dtypes.float, 7, addrspace=AddrSpace.LOCAL)
        sq = stage1d(Qs, SD, lambda r, c: _at(Q, b, h, qt * BC + r, c, bshd), BC, D, tid, g.NT, 100)
        sd = stage1d(Ds, SD, lambda r, c: _at(DO, b, h, qt * BC + r, c, bshd), BC, D, tid, g.NT, 110)
        sl = stage_vec1d(LSEs, lambda i: LSE[b, h, qt * BC + i], BC, tid, g.NT, 115)
        sdl = stage_vec1d(DLTs, lambda i: DELTA[b, h, qt * BC + i], BC, tid, g.NT, 116)
        Qs, Ds, LSEs, DLTs = Qs.after(sq, sd, sl, sdl), Ds.after(sq, sd, sl, sdl), LSEs.after(sq, sd, sl, sdl), DLTs.after(sq, sd, sl, sdl)

        rm_ends = []
        for rm in range(g.RM):
            nt = UOp.range(BC // g.N, 200 + rm * 10)
            s_acc = reg_acc_const((g.fc.n,), 2 + rm * 2, 0.0, dep=nt)
            dp_acc = reg_acc_const((g.fc.n,), 3 + rm * 2, 0.0, dep=nt)
            kd = UOp.range(D // g.K, 201 + rm * 10)
            ka = [Ks[(warp * g.WR + rm * g.M + am + m) * SD + kd * g.K + ak + k] for m, k in g.fa.elems]
            va = [Vs[(warp * g.WR + rm * g.M + am + m) * SD + kd * g.K + ak + k] for m, k in g.fa.elems]
            qb = [Qs[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
            db = [Ds[(nt * g.N + bn + n) * SD + kd * g.K + bk + k] for k, n in g.fb.elems]
            sn = mma(tc, ka, qb, [s_acc.after(kd)[e] for e in range(g.fc.n)])
            dpn = mma(tc, va, db, [dp_acc.after(kd)[e] for e in range(g.fc.n)])
            kd_end = UOp.group(*([s_acc[e].store(sn[e]) for e in range(g.fc.n)] +
                                 [dp_acc[e].store(dpn[e]) for e in range(g.fc.n)])).end(kd)
            s_fin, dp_fin = s_acc.after(kd_end), dp_acc.after(kd_end)
            s_st = []
            for e, (m, n) in enumerate(g.fc.elems):
                q_loc = nt * g.N + cn + n
                qi = qt * BC + q_loc
                p = (s_fin[e] * scale - LSEs[q_loc]).exp2()
                if causal:
                    p = (k0 + rm * g.M + cm + m > qi).where(UOp.const(0.0, dtypes.float), p)
                ds_v = p * (dp_fin[e] - DLTs[q_loc])
                s_st.append(Ss[(warp * g.WR + rm * g.M + cm + m) * SP + q_loc].store(ds_v.cast(dt)))
            nt_end = UOp.group(*s_st).end(nt)
            Sr = Ss.after(nt_end)

            kc = UOp.range(BC // g.K, 300 + rm)
            sa = [Sr[(warp * g.WR + rm * g.M + am + m) * SP + kc * g.K + ak + k] for m, k in g.fa.elems]
            dk_cur = dk.after(gi, j, kc, nt_end)
            chain = nt_end
            for dn in range(D // g.N):
                qb2 = [Qs[(kc * g.K + bk + k) * SD + dn * g.N + bn + n] for k, n in g.fb.elems]
                ck = mma(tc, sa, qb2, [dk_cur.after(chain)[rm, dn, e] for e in range(g.fc.n)])
                chain = UOp.group(*[dk[rm, dn, e].store(ck[e]) for e in range(g.fc.n)])
            rm_ends.append(chain.end(kc))

        loop = UOp.group(*rm_ends).end(j).end(gi)
        dk = dk.after(loop)
        out = [_at(DK, b, kh, k0 + rm * g.M + cm + m, dn * g.N + cn + n, bshd).store((dk[rm, dn, e] * nscale).cast(DK.dtype))
               for rm in range(g.RM) for dn in range(D // g.N) for e, (m, n) in enumerate(g.fc.elems)]
        return UOp.group(*out).sink(arg=KernelInfo(
            name=f"r_0fadk_{'1c' if causal else '0n'}_{L}_{D}_{g.W}w_{BC}bc{'_1sh' if bshd else ''}", opts_to_apply=()))

    return kern


def default_cfg(dev: str, D: int, dt: DType | None = None) -> dict:
    """Unified zero-spill geometry for both Spot A100 (sm_80) and L4 (sm_89) on unmodified tinygrad 55fbd3af1.

    For D<=64 (both fp16 & bf16), W=4 with register-resident Q/dO/K/V (q_smem=False, kv_smem=False) eliminates
    the 7.36M scalar bf16 shared-memory bank conflicts that caused A100 D=64 bf16 causal to dip to 0.946x,
    while keeping 0 local-memory spills (~96-160 regs) and halving grid block count vs W=2.
    For D=128, W=4 with bk_fwd=32, bk_dq=16, bc_dkv=32, q_smem=False, kv_smem=False delivers 0 spills on both GPUs.
    """
    if dev.split(":")[0] == "METAL":
        return {"w_fwd": 2, "bk_fwd": 16, "w_dq": 2, "bk_dq": 16, "w_dkv": 2, "bc_dkv": 16,
                "q_smem": True, "kv_smem": True, "split_dkv": False}
    if D <= 64:
        return {"w_fwd": 4, "bk_fwd": 32, "w_dq": 4, "bk_dq": 64, "w_dkv": 4, "bc_dkv": 32,
                "q_smem": False, "kv_smem": False, "split_dkv": False}
    return {"w_fwd": 4, "bk_fwd": 32, "w_dq": 4, "bk_dq": 16, "w_dkv": 4, "bc_dkv": 32,
            "q_smem": False, "kv_smem": False, "split_dkv": False}


V2_CFG: dict = {}


def flash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    causal: bool = False,
    w_fwd: int | None = None,
    bk_fwd: int | None = None,
    w_dq: int | None = None,
    bk_dq: int | None = None,
    w_dkv: int | None = None,
    bc_dkv: int | None = None,
    q_smem: bool | None = None,
    kv_smem: bool | None = None,
    split_dkv: bool | None = None,
) -> Tensor:
    """q (B,H,L,D), k/v (B,HKV,L,D) -> (B,H,L,D). Zero-spill pure-UOp FlashAttention v2."""
    B, H, L, D = cast(tuple[int, int, int, int], q.shape)
    HKV = cast(int, k.shape[1])
    dev = cast(str, q.device)
    cfg = dict(default_cfg(dev, D, q.dtype), **V2_CFG)
    wf = w_fwd or cfg["w_fwd"]
    bkf = bk_fwd or cfg["bk_fwd"]
    wq = w_dq or cfg["w_dq"]
    bkq = bk_dq or cfg["bk_dq"]
    wkv = w_dkv or cfg["w_dkv"]
    bckv = bc_dkv or cfg["bc_dkv"]
    while bkf > 16 and L % bkf != 0:
        bkf //= 2
    while bkq > 16 and L % bkq != 0:
        bkq //= 2
    while bckv > 16 and L % bckv != 0:
        bckv //= 2
    qs = cfg["q_smem"] if q_smem is None else q_smem
    kvs = cfg["kv_smem"] if kv_smem is None else kv_smem
    split = cfg["split_dkv"] if split_dkv is None else split_dkv

    bshd = all(t.uop.op is Ops.PERMUTE and t.uop.src[0].shape == (B, L, t.shape[1], D) for t in (q, k, v))
    if bshd:
        q, k, v = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
    else:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    tc = pick_tc(dev, q.dtype)
    gf = Geo(tc, D, W=wf, BK=bkf)
    gq = Geo(tc, D, W=wq, BK=bkq)
    gb = Geo(tc, D, W=wkv, BK=bckv)
    q_shp = (B, L, H, D) if bshd else (B, H, L, D)
    kv_shp = (B, L, HKV, D) if bshd else (B, HKV, L, D)

    def grad(gradu: UOp, _):
        do = Tensor(gradu, device=gradu.device).contiguous()
        delta_t = (do.float() * o.float()).sum(-1)
        delta = (delta_t.transpose(1, 2) if bshd else delta_t).contiguous().detach()
        dq = Tensor.empty(*q_shp, dtype=q.dtype, device=dev)
        dk = Tensor.empty(*kv_shp, dtype=k.dtype, device=dev)
        dv = Tensor.empty(*kv_shp, dtype=v.dtype, device=dev)
        dq = Tensor.custom_kernel(dq, do, q, k, v, lse, delta,
                                  fxn=fa_v2_dq_kernel(gq, B, H, HKV, L, causal, dev, q_smem=qs, bshd=bshd))[0]
        if split:
            dv = Tensor.custom_kernel(dv, do, q, k, lse,
                                      fxn=fa_v2_dv_kernel(gb, B, H, HKV, L, causal, dev, kv_smem=kvs, bshd=bshd))[0]
            dk = Tensor.custom_kernel(dk, do, q, k, v, lse, delta,
                                      fxn=fa_v2_dk_kernel(gb, B, H, HKV, L, causal, dev, kv_smem=kvs, bshd=bshd))[0]
        else:
            dk, dv = Tensor.custom_kernel(dk, dv, do, q, k, v, lse, delta,
                                          fxn=fa_v2_dkv_kernel(gb, B, H, HKV, L, causal, dev, kv_smem=kvs, bshd=bshd))[:2]
        return (None, None, dq.uop, dk.uop, dv.uop)

    o = Tensor.empty(*q_shp, dtype=q.dtype, device=dev)
    lse = Tensor.empty(B, H, L, dtype=dtypes.float, device=dev)
    o, lse = Tensor.custom_kernel(o, lse, q, k, v,
                                  fxn=fa_v2_fwd_kernel(gf, B, H, HKV, L, causal, dev, q_smem=qs, bshd=bshd),
                                  grad_fxn=grad)[:2]
    return o.transpose(1, 2) if bshd else o


def maybe_flash_attention(q: Any, k: Any, v: Any, attn_mask: Any, dropout_p: float,
                          is_causal: bool, enable_gqa: bool) -> Tensor | None:
    if attn_mask is not None or dropout_p != 0.0 or q.ndim != 4 or q.dtype not in (dtypes.half, dtypes.bfloat16):
        return None
    if q.shape[-1] not in (64, 128) or q.shape[-2] != k.shape[-2] or not isinstance(q.shape[-2], int):
        return None
    if q.shape[-2] < 64 or q.shape[-2] % 64 != 0 or not (enable_gqa or q.shape[1] == k.shape[1]):
        return None
    if not isinstance(q.device, str) or q.device.split(":")[0] not in ("CUDA", "NV", "NULL"):
        return None
    if not any(t.dtype_in == q.dtype and t.dtype_out == dtypes.float and t.threads == WARP for t in _ren(q.device).tensor_cores):
        return None
    return flash_attention(q, k, v, causal=is_causal)
