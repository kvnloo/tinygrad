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
# matmul2d element types. int8 x int8 accumulates and returns int32, everything else accumulates in float
MM_IN = {**NAX_IN, dtypes.int8: "int8_t"}
MM_OUT = {**NAX_OUT, dtypes.int32: "int"}

def nax_supported(device) -> bool: return bool(NAX) and isinstance(device, str) and device.startswith("METAL") and _nax_arch(device)

@functools.cache
def _nax_arch(device:str) -> bool:
  from tinygrad.device import Device
  arch = Device[device].renderer.target.arch
  return arch.startswith("Apple") and arch[5:].isdigit() and int(arch[5:]) >= 10

def _dyn(name:str, v:int) -> UOp:
  # a runtime int kernel argument bound to v. variables are positional kernel args that never reach the shader source, so one
  # Metal compile serves every value. the name carries the value because a graph may bind the same dimension to several values
  return UOp.variable(f"{name}_{v}", 1, 1 << 24).bind(v)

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
  # relaxed_precision stays false and the accumulator is float (int for int8 inputs), the result is rounded once on the way out
  acc_t = "int" if tin == "int8_t" else "float"
  def body(full:bool) -> str:
    # a tile that lies inside M reads and writes through views with static extents, so it carries no row bounds checks (the same
    # code a compile-time M would give). only the last, partial tile of rows takes the runtime-extent path
    if full:
      a_v = (f"tensor<device {tin}, extents<int,TM,K>, tensor_inline> mA(@A@ + @GM@*TM, extents<int,TM,K>(), array<int,2>{{1, M}});" if ta else
             f"tensor<device {tin}, extents<int,K,TM>, tensor_inline> mA(@A@ + @GM@*TM*K, extents<int,K,TM>(), array<int,2>{{1, K}});")
      c_v = f"tensor<device {tout}, extents<int,N,TM>, tensor_inline> mC(@C@ + @GM@*TM*N, extents<int,N,TM>(), array<int,2>{{1, N}});"
      a_set, c_sl = "", "mC.slice(@GN@*TN, 0)"
      a_use = "mA"
    else:
      a_v = (f"tensor<device {tin}, dextents<int,2>, tensor_inline> A(@A@, dextents<int,2>{a_ext}, array<int,2>{a_str});")
      c_v = f"tensor<device {tout}, dextents<int,2>, tensor_inline> C(@C@, dextents<int,2>(N, M), array<int,2>{{1, N}});"
      c_sl, a_use = "C.slice(@GN@*TN, @GM@*TM)", a_sl
    return f"""
  {a_v}
  {c_v}
  tensor<device {tin}, dextents<int,2>, tensor_inline> B(@B@, dextents<int,2>{b_ext}, array<int,2>{b_str});
  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), {str(ta).lower()}, {str(tb).lower()}, false);
  matmul2d<desc, execution_simdgroups<{SG}>> op;
  auto mAx = {a_use};
  auto mB = {b_sl};
  auto acc = op.get_destination_cooperative_tensor<decltype(mAx), decltype(mB), {acc_t}>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
  op.run(mAx, mB, acc);
  auto out = op.get_destination_cooperative_tensor<decltype(mAx), decltype(mB), {tout}>();
  #pragma unroll
  for (uint16_t i = 0; i < out.get_capacity(); ++i) if (out.is_valid_element(i)) out[i] = ({tout})acc[i];
  out.store({c_sl});"""
  # relaxed_precision stays false and the accumulator is float (int for int8 inputs), the result is rounded once on the way out
  code = f"""{{
  using namespace mpp::tensor_ops;
  const int M = @M@;
  constexpr int N = {N}, K = {K}, TM = {TM}, TN = {TN};
  if (@GM@ * TM >= M) return;
  if ((@GM@ + 1) * TM <= M) {{{body(True)}
  }} else {{{body(False)}
  }}
  (void)@L@;
}}"""
  code = code.replace("{", "{{").replace("}", "}}")
  for i,tok in enumerate(("@C@", "@A@", "@B@", "@GN@", "@GM@", "@L@", "@M@")): code = code.replace(tok, "{"+str(i)+"}")
  return code

def _nax_kernel(tin:DType, tout:DType, bs:int, M:int, N:int, K:int, ta:bool, tb:bool):
  TM, TN, SG = nax_tile(M)
  def fxn(C:UOp, A:UOp, B:UOp) -> UOp:
    code = _msl(MM_IN[tin], MM_OUT[tout], 0, N, K, TM, TN, SG, ta, tb)
    mv = _dyn("nax_m", M)
    b = UOp.range(bs, 0, AxisType.GLOBAL)
    # a static grid, rounded up to a power of two so one compile covers a whole octave of M. surplus threadgroups exit at the top
    gm = UOp.range(1 << max(0, (math.ceil(M/TM) - 1).bit_length()), 1, AxisType.GLOBAL)
    gn = UOp.range(math.ceil(N/TN), 2, AxisType.GLOBAL)
    # matmul2d with execution_simdgroups<SG> is only defined when the threadgroup is exactly SG simdgroups
    lid = UOp.range(32*SG, 3, AxisType.LOCAL)
    c, a, w = C.flatten(), A.flatten(), B.flatten()
    call = UOp.native(code, fmt=True).call(c.index(b*(M*N)), a.index(b*(M*K)), w.index(b*(K*N)), gn, gm, lid, mv)
    name = f"nax_{'b'*(bs>1)}mm{'_ta'*ta}{'_tb'*tb}_t{TM}_{N}_{K}"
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
    if not dtypes.is_float(ca.dtype): return (None, None, None)  # integer matmuls are not differentiable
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
  if x.ndim < 2 or w.ndim < 2 or x.dtype != w.dtype or x.dtype not in MM_IN or x.device != w.device: return None
  out_dtype = x.dtype if dtype is None else to_dtype(dtype)
  # int8 x int8 is only taken with an explicit int32 result (the default int8 result type would wrap)
  if x.dtype == dtypes.int8 and out_dtype != dtypes.int32: return None
  if out_dtype not in MM_OUT or (x.dtype != dtypes.int8 and out_dtype == dtypes.int32) or not all_int(x.shape) or not all_int(w.shape) or not nax_supported(x.device): return None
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

def _attn_msl(tin:str, D:int, DV:int, BQ:int, BK:int, SG:int, causal:bool, scale:float) -> str:
  code = f"""{{
  using namespace mpp::tensor_ops;
  const int LQ = @LQ@, LK = @LK@;
  constexpr int D = {D}, DV = {DV}, BQ = {BQ}, BK = {BK};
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
  for i,tok in enumerate(("@O@", "@Q@", "@K@", "@V@", "@GQ@", "@L@", "@LQ@", "@LK@")): code = code.replace(tok, "{"+str(i)+"}")
  return code

ATTN_BQ, ATTN_BK, ATTN_SG = 16, 32, 2

def _kv_batch(b:UOp, hq:int, hkv:int) -> UOp:
  # grouped query attention: query head h of a batch reads key/value head h // (hq // hkv), no copy of K or V
  return b if hq == hkv else (b // hq) * hkv + (b % hq) // (hq // hkv)

def _attn_kernel(tin:DType, bh:int, LQ:int, LK:int, D:int, DV:int, causal:bool, hq:int=1, hkv:int=1):
  BQ, BK, SG = ATTN_BQ, ATTN_BK, ATTN_SG
  def fxn(O:UOp, Q:UOp, K:UOp, V:UOp) -> UOp:
    code = _attn_msl(NAX_IN[tin], D, DV, BQ, BK, SG, causal, math.log2(math.e) / math.sqrt(D))
    # the sequence lengths are bound runtime ints: one Metal compile serves every LQ/LK instead of one per shape
    lq, lk = _dyn("nax_lq", LQ), _dyn("nax_lk", LK)
    b = UOp.range(bh, 0, AxisType.GLOBAL)
    gq = UOp.range((lq + (BQ*SG-1)) // (BQ*SG), 1, AxisType.GLOBAL)
    lid = UOp.range(32*SG, 2, AxisType.LOCAL)
    o, q, k, v = O.flatten(), Q.flatten(), K.flatten(), V.flatten()
    kvb = _kv_batch(b, hq, hkv)
    call = UOp.native(code, fmt=True).call(o.index(b*(lq*DV)), q.index(b*(lq*D)), k.index(kvb*(lk*D)), v.index(kvb*(lk*DV)), gq, lid, lq, lk)
    name = f"nax_attn{'_causal'*causal}{'_gqa'*(hq != hkv)}_{D}_{DV}"
    return o.after(call.end(b, gq, lid)).sink(arg=KernelInfo(name=name, opts_to_apply=()))
  return fxn

# ***** split-KV flash decoding *****
# a handful of query rows (decode, speculative verify) cannot fill a 16 row matmul2d tile, and attention there is a bandwidth bound
# read of K and V. one threadgroup owns RB query rows that share a key/value head (the REP query heads of a GQA group, so K and V are
# loaded once for all of them) and one chunk of the keys. inside it every simdgroup is split into key slots of LPK lanes, a lane
# loading VK contiguous elements of a key row (up to 16 bytes), reducing the dot product with simd shuffles and keeping a running
# (max, sum, V accumulator) in float. the slots merge through threadgroup memory. with more than one chunk the partial
# (unnormalized accumulator, max, sum) go to a float buffer and a second tiny kernel combines the chunks.
DEC_SG, DEC_UNR, DEC_RB, DEC_TARGET_TGS, DEC_MIN_ITERS, DEC_TG_FLOATS = 4, 4, 4, 256, 4, 6144
_DEC_RAW = {8: "uint4", 4: "uint2", 2: "uint", 1: "ushort"}
_DEC_CVT = {"half": "float(as_type<half>(u))", "bfloat": "as_type<float>(uint(u) << 16)"}

def _tmpl(code:str, consts:dict, toks:tuple[str, ...]) -> str:
  for k, v in consts.items(): code = code.replace(f"${k}$", str(v))
  code = code.replace("{", "{{").replace("}", "}}")
  for i, t in enumerate(toks): code = code.replace(t, "{"+str(i)+"}")
  return code

def _vec(d:int) -> int: return 8 if d % 8 == 0 else 4 if d % 4 == 0 else 2 if d % 2 == 0 else 1

def _dec_plan(B:int, hq:int, hkv:int, LQ:int, LK:int, D:int, DV:int) -> dict:
  rep = hq // hkv
  R = rep * LQ
  VK, VV = _vec(D), _vec(DV)
  nvk = D // VK
  lpk = min(32, 1 << (nvk - 1).bit_length())
  G = DEC_SG * (32 // lpk)
  RB = min(R, DEC_RB)
  while RB > 1 and G * RB * (DV + 2) > DEC_TG_FLOATS: RB //= 2
  nrb = math.ceil(R / RB)
  step = G * DEC_UNR
  ntg0 = B * hkv * nrb
  nsplit = max(1, min(math.ceil(LK / (step * DEC_MIN_ITERS)), math.ceil(DEC_TARGET_TGS / ntg0)))
  chunk = math.ceil(math.ceil(LK / nsplit) / step) * step
  return dict(VK=VK, VV=VV, LPK=lpk, G=G, RB=RB, nrb=nrb, NSPLIT=math.ceil(LK / chunk), CHUNK=chunk, ROWS=B * hq * LQ, REP=rep)

_DEC_MAIN = r"""{
  constexpr int LQ = $LQ$, LK = $LK$, D = $D$, DV = $DV$, HQ = $HQ$, HKV = $HKV$, REP = HQ / HKV, RB = $RB$;
  constexpr int NSPLIT = $NSPLIT$, CHUNK = $CHUNK$, ROWS = $ROWS$;
  constexpr int SG = $SG$, LPK = $LPK$, KPS = 32 / LPK, G = SG * KPS, UNR = $UNR$;
  constexpr int VK = $VK$, VV = $VV$, NVK = D / VK, NVV = DV / VV;
  constexpr int CK = (NVK + LPK - 1) / LPK, CV = (NVV + LPK - 1) / LPK;
  constexpr int CAUSAL = $CAUSAL$;  // 0 none, 1 top-left (query row i sees keys <= i), 2 bottom-right (the LQ queries are the LAST LQ positions: row i sees keys <= LK-LQ+i)
  constexpr float SCALE = $SCALE$f;
  typedef $RAWK$ rawk_t;
  typedef $RAWV$ rawv_t;
  auto cvt = [](ushort u) -> float { return $CVT$; };
  threadgroup float tg_m[G * RB], tg_l[G * RB];
  threadgroup float tg_acc[G * RB * DV];
  const int lid = @L@;
  const int sg = lid / 32, lane = lid % 32, ll = lane % LPK, grp = sg * KPS + lane / LPK;
  const int bkv = @GB@, r0 = (@GR@) * RB, sp = @GS@;
  const int batch = bkv / HKV, kvh = bkv % HKV;
  const int kbeg = sp * CHUNK, kend = min(LK, kbeg + CHUNK);
  device const ushort *Qp = (device const ushort *)(@Q@);
  device const ushort *Kp = (device const ushort *)(@K@) + (long)bkv * LK * D;
  device const ushort *Vp = (device const ushort *)(@V@) + (long)bkv * LK * DV;
  float q[RB][CK * VK], acc[RB][CV * VV], m[RB], l[RB];
  int rend[RB];
  #pragma unroll
  for (int i = 0; i < RB; i++) {
    const int r = r0 + i;
    const bool ok = r < REP * LQ;
    const int lq = ok ? r % LQ : 0;
    const long qr = ok ? (long)((batch * HQ + kvh * REP + r / LQ) * LQ + lq) : 0;
    rend[i] = !ok ? 0 : (CAUSAL == 0 ? LK : CAUSAL == 1 ? min(LK, lq + 1) : max(0, LK - LQ + lq + 1));
    m[i] = -INFINITY;
    l[i] = 0.0f;
    #pragma unroll
    for (int c = 0; c < CK; c++) {
      #pragma unroll
      for (int e = 0; e < VK; e++) {
        const int d = (c * LPK + ll) * VK + e;
        q[i][c * VK + e] = (ok && d < D) ? cvt(Qp[qr * D + d]) * SCALE : 0.0f;
      }
    }
    #pragma unroll
    for (int c = 0; c < CV * VV; c++) acc[i][c] = 0.0f;
  }
  for (int base = kbeg; base < kend; base += G * UNR) {
    rawk_t kr[UNR][CK];
    rawv_t vr[UNR][CV];
    int jv[UNR];
    #pragma unroll
    for (int u = 0; u < UNR; u++) {
      jv[u] = base + u * G + grp;
      const int jj = min(jv[u], kend - 1);
      #pragma unroll
      for (int c = 0; c < CK; c++) { const int vi = c * LPK + ll; kr[u][c] = vi < NVK ? *(device const rawk_t *)(Kp + (long)jj * D + vi * VK) : rawk_t(0); }
      #pragma unroll
      for (int c = 0; c < CV; c++) { const int vi = c * LPK + ll; vr[u][c] = vi < NVV ? *(device const rawv_t *)(Vp + (long)jj * DV + vi * VV) : rawv_t(0); }
    }
    float s[UNR][RB];
    #pragma unroll
    for (int u = 0; u < UNR; u++) {
      #pragma unroll
      for (int i = 0; i < RB; i++) {
        float a = 0.0f;
        #pragma unroll
        for (int c = 0; c < CK; c++) {
          thread const ushort *kp = (thread const ushort *)&kr[u][c];
          #pragma unroll
          for (int e = 0; e < VK; e++) a += q[i][c * VK + e] * cvt(kp[e]);
        }
        #pragma unroll
        for (int o = LPK / 2; o > 0; o /= 2) a += simd_shuffle_xor(a, (ushort)o);
        s[u][i] = (jv[u] < rend[i] && jv[u] < kend) ? a : -INFINITY;
      }
    }
    #pragma unroll
    for (int i = 0; i < RB; i++) {
      float mx = s[0][i];
      #pragma unroll
      for (int u = 1; u < UNR; u++) mx = max(mx, s[u][i]);
      const float mn = max(m[i], mx);
      const float alpha = (m[i] == -INFINITY) ? 0.0f : exp2(m[i] - mn);
      float p[UNR], ps = 0.0f;
      #pragma unroll
      for (int u = 0; u < UNR; u++) { p[u] = (s[u][i] == -INFINITY) ? 0.0f : exp2(s[u][i] - mn); ps += p[u]; }
      l[i] = l[i] * alpha + ps;
      m[i] = mn;
      #pragma unroll
      for (int c = 0; c < CV; c++) {
        #pragma unroll
        for (int e = 0; e < VV; e++) {
          float a = acc[i][c * VV + e] * alpha;
          #pragma unroll
          for (int u = 0; u < UNR; u++) a += p[u] * cvt(((thread const ushort *)&vr[u][c])[e]);
          acc[i][c * VV + e] = a;
        }
      }
    }
  }
  #pragma unroll
  for (int i = 0; i < RB; i++) {
    if (ll == 0) { tg_m[grp * RB + i] = m[i]; tg_l[grp * RB + i] = l[i]; }
    #pragma unroll
    for (int c = 0; c < CV; c++) {
      const int vi = c * LPK + ll;
      if (vi < NVV) {
        #pragma unroll
        for (int e = 0; e < VV; e++) tg_acc[(grp * RB + i) * DV + vi * VV + e] = acc[i][c * VV + e];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = lid; idx < RB * DV; idx += 32 * SG) {
    const int i = idx / DV, d = idx % DV, r = r0 + i;
    if (r >= REP * LQ) continue;
    const int lq = r % LQ;
    const long qr = (long)((batch * HQ + kvh * REP + r / LQ) * LQ + lq);
    float M = -INFINITY;
    for (int g = 0; g < G; g++) M = max(M, tg_m[g * RB + i]);
    float num = 0.0f, den = 0.0f;
    for (int g = 0; g < G; g++) {
      const float mg = tg_m[g * RB + i];
      const float w = (mg == -INFINITY) ? 0.0f : exp2(mg - M);
      num += w * tg_acc[(g * RB + i) * DV + d];
      den += w * tg_l[g * RB + i];
    }
    $STORE$
  }
}"""
_DEC_STORE1 = "((device $T$ *)(@O@))[qr * DV + d] = ($T$)(den > 0.0f ? num / den : 0.0f);"
_DEC_STOREN = """device float *Pp = (device float *)(@O@) + ((long)sp * ROWS + qr) * (DV + 2);
    Pp[d] = num;
    if (d == 0) { Pp[DV] = M; Pp[DV + 1] = den; }"""
_DEC_COMBINE = r"""{
  constexpr int DV = $DV$, NSPLIT = $NSPLIT$, ROWS = $ROWS$;
  device const float *Pp = (device const float *)(@P@);
  const int lid = @L@;
  const long row = @GR@;
  for (int d = lid; d < DV; d += 128) {
    float M = -INFINITY;
    for (int s = 0; s < NSPLIT; s++) M = max(M, Pp[(s * ROWS + row) * (DV + 2) + DV]);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < NSPLIT; s++) {
      device const float *pp = Pp + (s * ROWS + row) * (DV + 2);
      const float w = (pp[DV] == -INFINITY) ? 0.0f : exp2(pp[DV] - M);
      num += w * pp[d];
      den += w * pp[DV + 1];
    }
    ((device $T$ *)(@O@))[row * DV + d] = ($T$)(den > 0.0f ? num / den : 0.0f);
  }
}"""

def _dec_kernel(tin:DType, B:int, hq:int, hkv:int, LQ:int, LK:int, D:int, DV:int, causal:bool, plan:dict):
  T = NAX_IN[tin]
  split = plan["NSPLIT"] > 1
  consts = dict(LQ=LQ, LK=LK, D=D, DV=DV, HQ=hq, HKV=hkv, RB=plan["RB"], NSPLIT=plan["NSPLIT"], CHUNK=plan["CHUNK"], ROWS=plan["ROWS"],
                SG=DEC_SG, LPK=plan["LPK"], UNR=DEC_UNR, VK=plan["VK"], VV=plan["VV"], CAUSAL=int(causal),
                SCALE=repr(math.log2(math.e) / math.sqrt(D)), RAWK=_DEC_RAW[plan["VK"]], RAWV=_DEC_RAW[plan["VV"]], CVT=_DEC_CVT[T], T=T)
  body = _DEC_MAIN.replace("$STORE$", _DEC_STOREN if split else _DEC_STORE1)
  code = _tmpl(body, consts, ("@O@", "@Q@", "@K@", "@V@", "@GB@", "@GR@", "@GS@", "@L@"))
  def fxn(O:UOp, Q:UOp, K:UOp, V:UOp) -> UOp:
    b = UOp.range(B*hkv, 0, AxisType.GLOBAL)
    rb = UOp.range(plan["nrb"], 1, AxisType.GLOBAL)
    sp = UOp.range(plan["NSPLIT"], 2, AxisType.GLOBAL)
    lid = UOp.range(32*DEC_SG, 3, AxisType.LOCAL)
    o, q, k, v = O.flatten(), Q.flatten(), K.flatten(), V.flatten()
    call = UOp.native(code, fmt=True).call(o.index(0), q.index(0), k.index(0), v.index(0), b, rb, sp, lid)
    name = f"nax_decode{'_causal'*(causal==1)}{'_spec'*(causal==2)}{'_split'*split}_{hq}_{hkv}_{LQ}_{LK}_{D}_{DV}"
    return o.after(call.end(b, rb, sp, lid)).sink(arg=KernelInfo(name=name, opts_to_apply=()))
  return fxn

def _dec_combine_kernel(tin:DType, DV:int, plan:dict):
  T = NAX_IN[tin]
  code = _tmpl(_DEC_COMBINE, dict(DV=DV, NSPLIT=plan["NSPLIT"], ROWS=plan["ROWS"], T=T), ("@O@", "@P@", "@GR@", "@L@"))
  def fxn(O:UOp, P:UOp, Q:UOp, K:UOp, V:UOp) -> UOp:
    # q, k and v are not read, they only tie the custom gradient to the combine that produces the attention output
    row = UOp.range(plan["ROWS"], 0, AxisType.GLOBAL)
    lid = UOp.range(128, 1, AxisType.LOCAL)
    o, p = O.flatten(), P.flatten()
    call = UOp.native(code, fmt=True).call(o.index(0), p.index(0), row, lid)
    return o.after(call.end(row, lid)).sink(arg=KernelInfo(name=f"nax_decode_combine_{plan['NSPLIT']}_{plan['ROWS']}_{DV}", opts_to_apply=()))
  return fxn

def nax_spec_sdpa(q:Tensor, k:Tensor, v:Tensor, enable_gqa:bool=True) -> Tensor|None:
  """speculative-verify attention: q is (..., hq, LQ, D) holding the LAST LQ positions of a length-LK sequence, k/v are (..., hkv, LK, D)
  already including those LQ positions. query row i attends to keys <= LK-LQ+i. the hq/hkv x LQ rows of one KV head are flattened into one
  pass over K/V (4 GQA x 4 draft positions = 16 rows) so a draft verify streams the KV cache once. inference only (no gradient)."""
  def reference(q, k, v):
    raise RuntimeError("nax_spec_sdpa is inference only")
  if q.shape[-2] >= ATTN_BQ: return None
  return nax_sdpa(q, k, v, None, 0.0, 2, reference, enable_gqa)

def nax_sdpa(q:Tensor, k:Tensor, v:Tensor, attn_mask, dropout_p:float, is_causal:bool|int, reference, enable_gqa:bool=False) -> Tensor|None:
  """fused attention on the neural accelerators, or None when this call does not qualify. reference(q, k, v) is the
  unfused definition, its gradient is the backward. with enable_gqa k and v have fewer heads (dim -3) than q and are read in place"""
  if attn_mask is not None or dropout_p != 0.0 or q.ndim < 2 or not (q.dtype == k.dtype == v.dtype) or q.dtype not in NAX_IN: return None
  if not (q.device == k.device == v.device) or not all(all_int(t.shape) for t in (q, k, v)) or not nax_supported(q.device): return None
  if q.ndim != k.ndim or k.ndim != v.ndim: return None
  hq = hkv = 1
  if enable_gqa:
    if q.ndim < 3 or v.shape[-3] != k.shape[-3] or not (q.shape[:-3] == k.shape[:-3] == v.shape[:-3]): return None
    hq, hkv = q.shape[-3], k.shape[-3]
    if hkv < 1 or hq % hkv: return None
  elif not (q.shape[:-2] == k.shape[:-2] == v.shape[:-2]): return None
  (LQ, D), (LK, DK), (LV, DV) = q.shape[-2:], k.shape[-2:], v.shape[-2:]
  if D != DK or LK != LV or LK < 1 or LQ < 1 or D > 256 or DV > 256: return None
  from tinygrad.tensor import Tensor
  bq = prod(q.shape[:-2])
  bkv = bq // hq * hkv
  qc, kc, vc = q.reshape(bq, LQ, D).contiguous(), k.reshape(bkv, LK, D).contiguous(), v.reshape(bkv, LK, DV).contiguous()
  def grad_fxn(grad:UOp, call:UOp):
    tq, tk, tv = (Tensor(u) for u in call.src[-3:])
    out = reference(tq.reshape(q.shape), tk.reshape(k.shape), tv.reshape(v.shape))
    return (*(None for _ in call.src[1:-3]), *(g.uop for g in out.gradient(tq, tk, tv, gradient=Tensor(grad).reshape(out.shape))))
  if LQ >= ATTN_BQ:
    out = Tensor.invalids(bq, LQ, DV, dtype=q.dtype, device=q.device)
    out = out.custom_kernel(qc, kc, vc, fxn=_attn_kernel(q.dtype, bq, LQ, LK, D, DV, is_causal, hq, hkv), grad_fxn=grad_fxn)[0]
  else:
    plan = _dec_plan(bq // hq, hq, hkv, LQ, LK, D, DV)
    if plan["NSPLIT"] == 1:
      out = Tensor.invalids(bq, LQ, DV, dtype=q.dtype, device=q.device)
      out = out.custom_kernel(qc, kc, vc, fxn=_dec_kernel(q.dtype, bq // hq, hq, hkv, LQ, LK, D, DV, is_causal, plan), grad_fxn=grad_fxn)[0]
    else:
      part = Tensor.invalids(plan["NSPLIT"], plan["ROWS"], DV + 2, dtype=dtypes.float, device=q.device)
      part = part.custom_kernel(qc, kc, vc, fxn=_dec_kernel(q.dtype, bq // hq, hq, hkv, LQ, LK, D, DV, is_causal, plan))[0]
      out = Tensor.invalids(bq, LQ, DV, dtype=q.dtype, device=q.device)
      out = out.custom_kernel(part, qc, kc, vc, fxn=_dec_combine_kernel(q.dtype, DV, plan), grad_fxn=grad_fxn)[0]
  return out.reshape(*q.shape[:-1], DV)
