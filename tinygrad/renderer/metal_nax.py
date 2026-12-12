# matmul on the Apple10+ (M5) neural accelerators through Metal Performance Primitives tensor_ops::matmul2d
# the op runs a whole (TM x TN) output tile per threadgroup and stages operands internally, so it does not fit the
# per-lane fragment model of tensor_cores. instead the matmul is a custom kernel whose body is one native MSL block.
from __future__ import annotations
import math, functools
from typing import TYPE_CHECKING
from tinygrad.dtype import dtypes, DType, DTypeLike, to_dtype
from tinygrad.helpers import prod, all_int, NAX
from tinygrad.uop.ops import UOp, Ops, KernelInfo, AxisType
if TYPE_CHECKING: from tinygrad.tensor import Tensor

NAX_IN = {dtypes.half: "half", dtypes.bfloat16: "bfloat"}
NAX_OUT = {**NAX_IN, dtypes.float: "float"}

def nax_supported(device) -> bool: return bool(NAX) and isinstance(device, str) and device.startswith("METAL") and _nax_arch(device)

@functools.cache
def _nax_arch(device:str) -> bool:
  from tinygrad.device import Device
  arch = Device[device].renderer.target.arch
  return arch.startswith("Apple") and arch[5:].isdigit() and int(arch[5:]) >= 10

def nax_tile(M:int) -> tuple[int, int, int]:
  # (TM, TN, simdgroups). a 128x64 tile on 4 simdgroups is the fastest large tile, 128x128 spills.
  # small M wastes most of a tall tile, so shrink TM (and the simdgroups that share it) to the next tile that covers M
  if M <= 16: return 16, 64, 1
  if M <= 32: return 32, 64, 2
  if M <= 64: return 64, 64, 4
  return 128, 64, 4

def _msl(tin:str, tout:str, M:int, N:int, K:int, TM:int, TN:int, SG:int, ta:bool, tb:bool) -> str:
  # tensor extent 0 is the fastest-varying dim, so a row-major (rows, cols) matrix is extents(cols, rows) with strides {1, cols}
  # A is (M, K), or stored (K, M) when ta. B is (K, N), or stored (N, K) when tb
  a_ext, a_str, a_sl = ("(M, K)", "{1, M}", "A.slice(@GM@*TM, 0)") if ta else ("(K, M)", "{1, K}", "A.slice(0, @GM@*TM)")
  b_ext, b_str, b_sl = ("(K, N)", "{1, K}", "B.slice(0, @GN@*TN)") if tb else ("(N, K)", "{1, N}", "B.slice(@GN@*TN, 0)")
  # relaxed_precision stays false and the accumulator is float, the result is rounded once on the way out
  code = f"""{{
  using namespace mpp::tensor_ops;
  constexpr int M = {M}, N = {N}, K = {K}, TM = {TM}, TN = {TN};
  tensor<device {tin}, dextents<int,2>, tensor_inline> A(@A@, dextents<int,2>{a_ext}, array<int,2>{a_str});
  tensor<device {tin}, dextents<int,2>, tensor_inline> B(@B@, dextents<int,2>{b_ext}, array<int,2>{b_str});
  tensor<device {tout}, dextents<int,2>, tensor_inline> C(@C@, dextents<int,2>(N, M), array<int,2>{{1, N}});
  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), {str(ta).lower()}, {str(tb).lower()}, false);
  matmul2d<desc, execution_simdgroups<{SG}>> op;
  auto mA = {a_sl};
  auto mB = {b_sl};
  auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
  op.run(mA, mB, acc);
  auto out = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), {tout}>();
  #pragma unroll
  for (uint16_t i = 0; i < out.get_capacity(); ++i) if (out.is_valid_element(i)) out[i] = ({tout})acc[i];
  out.store(C.slice(@GN@*TN, @GM@*TM));
  (void)@L@;
}}"""
  code = code.replace("{", "{{").replace("}", "}}")
  for i,tok in enumerate(("@C@", "@A@", "@B@", "@GN@", "@GM@", "@L@")): code = code.replace(tok, "{"+str(i)+"}")
  return code

def _nax_kernel(tin:DType, tout:DType, bs:int, M:int, N:int, K:int, ta:bool, tb:bool):
  TM, TN, SG = nax_tile(M)
  def fxn(C:UOp, A:UOp, B:UOp) -> UOp:
    code = _msl(NAX_IN[tin], NAX_OUT[tout], M, N, K, TM, TN, SG, ta, tb)
    b = UOp.range(bs, 0, AxisType.GLOBAL)
    gm = UOp.range(math.ceil(M/TM), 1, AxisType.GLOBAL)
    gn = UOp.range(math.ceil(N/TN), 2, AxisType.GLOBAL)
    # matmul2d with execution_simdgroups<SG> is only defined when the threadgroup is exactly SG simdgroups
    lid = UOp.range(32*SG, 3, AxisType.LOCAL)
    c, a, w = C.flatten(), A.flatten(), B.flatten()
    call = UOp.native(code, fmt=True).call(c.index(b*(M*N)), a.index(b*(M*K)), w.index(b*(K*N)), gn, gm, lid)
    name = f"nax_{'b'*(bs>1)}mm{'_ta'*ta}{'_tb'*tb}_{M}_{N}_{K}"
    return c.after(call.end(b, gm, gn, lid)).sink(arg=KernelInfo(name=name, opts_to_apply=()))
  return fxn

def _untranspose(t:Tensor) -> tuple[Tensor, bool]:
  # x.T of a matrix is a PERMUTE swapping the last two dims: pass the base and let matmul2d read it transposed
  u, n = t.uop, t.ndim
  if u.op is Ops.PERMUTE and u.marg == tuple(range(n-2)) + (n-1, n-2):
    from tinygrad.tensor import Tensor
    return Tensor(u.src[0]), True
  return t, False

def _mm(a:Tensor, b:Tensor, out_dtype:DType, M:int, N:int, K:int, bs:int) -> Tensor:
  # a is logically (bs, M, K) and b (bs, K, N); either may be passed as its stored-transposed base
  from tinygrad.tensor import Tensor
  a, ta = _untranspose(a)
  b, tb = _untranspose(b)
  a, b = a.contiguous(), b.contiguous()
  def grad_fxn(grad:UOp, call:UOp):
    ca, cb = Tensor(call.src[2]), Tensor(call.src[3])
    g = Tensor(grad).reshape(bs, M, N)
    la = ca.reshape(bs, K, M).transpose(-1, -2) if ta else ca.reshape(bs, M, K)
    lb = cb.reshape(bs, N, K).transpose(-1, -2) if tb else cb.reshape(bs, K, N)
    # dA = dC @ B^T, dB = A^T @ dC, both are matmuls again and take this path when they qualify
    ga = g.matmul(lb.transpose(-1, -2), dtype=ca.dtype)
    gb = la.transpose(-1, -2).matmul(g, dtype=cb.dtype)
    if ta: ga = ga.transpose(-1, -2)
    if tb: gb = gb.transpose(-1, -2)
    return (None, ga.reshape(ca.shape).uop, gb.reshape(cb.shape).uop)
  out = Tensor.invalids(bs, M, N, dtype=out_dtype, device=a.device)
  return out.custom_kernel(a, b, fxn=_nax_kernel(a.dtype, out_dtype, bs, M, N, K, ta, tb), grad_fxn=grad_fxn)[0]

def nax_dot(x:Tensor, w:Tensor, dtype:DTypeLike|None) -> Tensor|None:
  """x @ w on the neural accelerators, or None when this matmul does not qualify"""
  if x.ndim < 2 or w.ndim < 2 or x.dtype != w.dtype or x.dtype not in NAX_IN or x.device != w.device: return None
  out_dtype = x.dtype if dtype is None else to_dtype(dtype)
  if out_dtype not in NAX_OUT or not all_int(x.shape) or not all_int(w.shape) or not nax_supported(x.device): return None
  (M, K), N = x.shape[-2:], w.shape[-1]
  if w.shape[-2] != K: return None
  # a matrix-vector product is a bandwidth bound reduce, the tile op leaves most of a 16 row tile empty there
  if M < 2 or N < 2: return None
  if w.ndim == 2:
    # (..., M, K) @ (K, N): fold the batch into M
    rows = prod(x.shape[:-1])
    return _mm(x.reshape(rows, K) if x.ndim > 2 else x, w, out_dtype, rows, N, K, 1).reshape(*x.shape[:-1], N)
  if x.shape[:-2] != w.shape[:-2]: return None
  bs = prod(x.shape[:-2])
  # merge the batch dims. a 3D operand keeps a transposing permute visible, a reshaped one is made contiguous instead
  xa = x if x.ndim == 3 else x.reshape(bs, M, K)
  wb = w if w.ndim == 3 else w.reshape(bs, K, N)
  return _mm(xa, wb, out_dtype, M, N, K, bs).reshape(*x.shape[:-2], M, N)

# ***** fused attention *****
# softmax(q @ k^T * scale [+ causal mask]) @ v in one kernel with an online softmax, so the (Lq, Lk) score matrix never
# reaches memory. every simdgroup owns BQ query rows and walks the keys BK at a time: S = Q K^T into a float cooperative
# tensor, row max/sum with reduce_rows, P in half fed straight back as the left input of O += P V.
# cooperative inputs and row maps only exist for single simdgroup ops, so the threadgroup is SG independent simdgroups.

def _attn_msl(tin:str, LQ:int, LK:int, D:int, DV:int, BQ:int, BK:int, SG:int, causal:bool, scale:float) -> str:
  code = f"""{{
  using namespace mpp::tensor_ops;
  constexpr int LQ = {LQ}, LK = {LK}, D = {D}, DV = {DV}, BQ = {BQ}, BK = {BK};
  // the softmax runs in base 2, so the score scale carries log2(e)
  constexpr float SCALE = {scale!r}f;
  threadgroup float rowbuf[{SG}][BQ];
  const int sg = (@L@) / 32;
  const int q0 = ((@GQ@) * {SG} + sg) * BQ;
  if (q0 < LQ) {{
    tensor<device {tin}, dextents<int,2>, tensor_inline> Q(@Q@, dextents<int,2>(D, LQ), array<int,2>{{1, D}});
    tensor<device {tin}, dextents<int,2>, tensor_inline> K(@K@, dextents<int,2>(D, LK), array<int,2>{{1, D}});
    tensor<device {tin}, dextents<int,2>, tensor_inline> V(@V@, dextents<int,2>(DV, LK), array<int,2>{{1, DV}});
    tensor<device {tin}, dextents<int,2>, tensor_inline> O(@O@, dextents<int,2>(DV, LQ), array<int,2>{{1, DV}});
    // a static inner dimension has to be a multiple of 16
    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D % 16 == 0 ? D : static_cast<int>(dynamic_extent), false, true, false);
    // P@V adds into the running output, Q@K^T overwrites the scores
    constexpr auto pv_desc = matmul2d_descriptor(BQ, DV, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto mQ = Q.slice(0, q0);
    using KT = decltype(K.slice(0, 0));
    using VT = decltype(V.slice(0, 0));
    auto S = qk_op.get_destination_cooperative_tensor<decltype(mQ), KT, float>();
    auto P = qk_op.get_destination_cooperative_tensor<decltype(mQ), KT, {tin}>();
    auto m = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), KT, float>();
    auto l = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), KT, float>();
    auto bm = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), KT, float>();
    auto bs = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), KT, float>();
    using PT = decltype(pv_op.get_left_input_cooperative_tensor<{tin}, {tin}, float>(P));
    auto Oc = pv_op.get_destination_cooperative_tensor<PT, VT, float>();
    #pragma unroll
    for (uint16_t i = 0; i < m.get_capacity(); ++i) if (m.is_valid_element(i)) {{ m[i] = -INFINITY; l[i] = 0; }}
    #pragma unroll
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) Oc[i] = 0;
    threadgroup float *rb = rowbuf[sg];
    const int kend = {"min(LK, q0 + BQ)" if causal else "LK"};
    for (int k0 = 0; k0 < kend; k0 += BK) {{
      auto mK = K.slice(0, k0);
      auto mV = V.slice(0, k0);
      qk_op.run(mQ, mK, S);
      // keys past the end (and above the diagonal when causal) drop out of the softmax
      #pragma unroll
      for (uint16_t i = 0; i < S.get_capacity(); ++i) if (S.is_valid_element(i)) {{
        auto idx = S.get_multidimensional_index(i);
        const int col = k0 + idx[0];
        const bool keep = col < LK{" && col <= q0 + idx[1]" if causal else ""};
        S[i] = keep ? S[i] * SCALE : -INFINITY;
      }}
      reduce_rows(S, bm, reduction_operation::max, -INFINITY);
      // new running max; the old sum and output are rescaled by alpha = exp2(m_old - m_new)
      #pragma unroll
      for (uint16_t i = 0; i < m.get_capacity(); ++i) if (m.is_valid_element(i)) {{
        const float mn = max(m[i], bm[i]);
        bm[i] = (m[i] == -INFINITY) ? 0.0f : exp2(m[i] - mn);
        m[i] = mn;
      }}
      for (auto it = S.begin(); it != S.end(); it++) {{
        auto mit = m.map_iterator(it);
        *it = (*mit == -INFINITY) ? 0.0f : exp2(*it - *mit);
      }}
      reduce_rows(S, bs, reduction_operation::sum, 0.0f);
      #pragma unroll
      for (uint16_t i = 0; i < l.get_capacity(); ++i) if (l.is_valid_element(i)) {{
        l[i] = l[i] * bm[i] + bs[i];
        rb[bm.get_multidimensional_index(i)[0]] = bm[i];
      }}
      simdgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) Oc[i] *= rb[Oc.get_multidimensional_index(i)[1]];
      #pragma unroll
      for (uint16_t i = 0; i < S.get_capacity(); ++i) if (S.is_valid_element(i)) P[i] = ({tin})S[i];
      auto Pin = pv_op.get_left_input_cooperative_tensor<{tin}, {tin}, float>(P);
      pv_op.run(Pin, mV, Oc);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
    #pragma unroll
    for (uint16_t i = 0; i < l.get_capacity(); ++i) if (l.is_valid_element(i)) rb[l.get_multidimensional_index(i)[0]] = 1.0f / l[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto Oo = pv_op.get_destination_cooperative_tensor<PT, VT, {tin}>();
    #pragma unroll
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) Oo[i] = ({tin})(Oc[i] * rb[Oc.get_multidimensional_index(i)[1]]);
    Oo.store(O.slice(0, q0));
  }}
}}"""
  code = code.replace("{", "{{").replace("}", "}}")
  for i,tok in enumerate(("@O@", "@Q@", "@K@", "@V@", "@GQ@", "@L@")): code = code.replace(tok, "{"+str(i)+"}")
  return code

ATTN_BQ, ATTN_BK, ATTN_SG = 16, 32, 2

def _attn_kernel(tin:DType, bh:int, LQ:int, LK:int, D:int, DV:int, causal:bool):
  BQ, BK, SG = ATTN_BQ, ATTN_BK, ATTN_SG
  def fxn(O:UOp, Q:UOp, K:UOp, V:UOp) -> UOp:
    code = _attn_msl(NAX_IN[tin], LQ, LK, D, DV, BQ, BK, SG, causal, math.log2(math.e) / math.sqrt(D))
    b = UOp.range(bh, 0, AxisType.GLOBAL)
    gq = UOp.range(math.ceil(LQ/(BQ*SG)), 1, AxisType.GLOBAL)
    lid = UOp.range(32*SG, 2, AxisType.LOCAL)
    o, q, k, v = O.flatten(), Q.flatten(), K.flatten(), V.flatten()
    call = UOp.native(code, fmt=True).call(o.index(b*(LQ*DV)), q.index(b*(LQ*D)), k.index(b*(LK*D)), v.index(b*(LK*DV)), gq, lid)
    name = f"nax_attn{'_causal'*causal}_{LQ}_{LK}_{D}_{DV}"
    return o.after(call.end(b, gq, lid)).sink(arg=KernelInfo(name=name, opts_to_apply=()))
  return fxn

def nax_sdpa(q:Tensor, k:Tensor, v:Tensor, attn_mask, dropout_p:float, is_causal:bool, reference) -> Tensor|None:
  """fused attention on the neural accelerators, or None when this call does not qualify. reference(q, k, v) is the
  unfused definition, its gradient is the backward"""
  if attn_mask is not None or dropout_p != 0.0 or q.ndim < 2 or not (q.dtype == k.dtype == v.dtype) or q.dtype not in NAX_IN: return None
  if not (q.device == k.device == v.device) or not all(all_int(t.shape) for t in (q, k, v)) or not nax_supported(q.device): return None
  if q.ndim != k.ndim or k.ndim != v.ndim or not (q.shape[:-2] == k.shape[:-2] == v.shape[:-2]): return None
  (LQ, D), (LK, DK), (LV, DV) = q.shape[-2:], k.shape[-2:], v.shape[-2:]
  # the output accumulator is BQ x DV floats per simdgroup, and BQ query rows is the smallest tile
  if D != DK or LK != LV or LK < 1 or LQ < ATTN_BQ or D > 256 or DV > 256: return None
  from tinygrad.tensor import Tensor
  bh = prod(q.shape[:-2])
  qc, kc, vc = q.reshape(bh, LQ, D).contiguous(), k.reshape(bh, LK, D).contiguous(), v.reshape(bh, LK, DV).contiguous()
  def grad_fxn(grad:UOp, call:UOp):
    tq, tk, tv = (Tensor(u) for u in call.src[2:5])
    out = reference(tq, tk, tv)
    return (None, *(g.uop for g in out.gradient(tq, tk, tv, gradient=Tensor(grad).reshape(out.shape))))
  out = Tensor.invalids(bh, LQ, DV, dtype=q.dtype, device=q.device)
  out = out.custom_kernel(qc, kc, vc, fxn=_attn_kernel(q.dtype, bh, LQ, LK, D, DV, is_causal), grad_fxn=grad_fxn)[0]
  return out.reshape(*q.shape[:-1], DV)
