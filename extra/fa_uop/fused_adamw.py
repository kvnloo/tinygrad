"""Pure-UOp 1-kernel fused AdamW optimizer step (updates p, m, v in-place in a single vectorized kernel)."""
from __future__ import annotations
from typing import TYPE_CHECKING
from tinygrad.device import Device
from tinygrad.dtype import dtypes
from tinygrad.helpers import unwrap
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, UOp

if TYPE_CHECKING:
  from tinygrad.nn.optim import LAMB


def make_adamw_kernel(n: int, b1: float, b2: float, eps: float, wd: float, has_local: bool):
  vec = 4 if has_local and n % 4 == 0 else 1
  th = min(128, n // vec) if has_local else 1
  gr = (n // vec + th - 1) // th if has_local else 1
  exact = (not has_local) or (gr * th * vec == n)

  def kern(P: UOp, M: UOp, V: UOp, G: UOp, B1T: UOp, B2T: UOp, LR: UOp) -> UOp:
    if has_local:
      u = UOp.range(vec, 0, AxisType.UPCAST) if vec > 1 else None
      idx = (UOp.special(gr, "gidx0") * th + UOp.special(th, "lidx0")) * vec + (u if u is not None else 0)
    else:
      u = UOp.range(n, 0)
      idx = u
    ix = idx if exact else idx.valid(idx < n)
    gv, mv, vv, pv = G[ix].cast(dtypes.float), M[ix].cast(dtypes.float), V[ix].cast(dtypes.float), P[ix].cast(dtypes.float)
    mn = (mv * b1 + gv * (1.0 - b1)).cast(M.dtype)
    vn = (vv * b2 + gv * gv * (1.0 - b2)).cast(V.dtype)
    m_hat = mn.cast(dtypes.float) / (1.0 - B1T[0])
    v_hat = vn.cast(dtypes.float) / (1.0 - B2T[0])
    up = m_hat / (v_hat.sqrt() + eps) + pv * wd
    pn = (pv - LR[0] * up).cast(P.dtype)
    st = UOp.group(M[ix].store(mn), V[ix].store(vn), P[ix].store(pn))
    return (st.end(u) if u is not None else st).sink(arg=KernelInfo(name=f"r_0adamw_{n}", opts_to_apply=()))

  return kern


def fused_adamw_schedule_step(opt: LAMB) -> list[Tensor]:
  assert isinstance(opt.device, str)
  if any(x.uop.base.op is not Ops.BUFFER for x in opt.m + opt.v):
    Tensor.realize(*[x.contiguous() for x in opt.m + opt.v])
  has_local, lr = Device[opt.device].renderer.has_local, opt.lr.reshape(1)
  opt.b1_t *= opt.b1
  opt.b2_t *= opt.b2
  outs: list[Tensor] = [opt.b1_t, opt.b2_t]
  for i, t in enumerate(opt.params):
    g, n = unwrap(t.grad), int(t.numel())
    if g.device != opt.m[i].device:
      g = g.contiguous().to(opt.m[i].device)
    kern = make_adamw_kernel(n, opt.b1, opt.b2, opt.eps, opt.wd, has_local)
    outs.append(Tensor.custom_kernel(
      t.detach().reshape(-1), opt.m[i].reshape(-1), opt.v[i].reshape(-1),
      g.reshape(-1), opt.b1_t, opt.b2_t, lr, fxn=kern,
    )[0])
  return outs + opt.buffers
