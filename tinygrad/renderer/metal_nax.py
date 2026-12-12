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
