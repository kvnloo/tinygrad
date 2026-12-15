# packed Q4_0 GEMV / draft-verify on Metal: y[l, n] = sum_k x[l, k] * dequant(W[n, k]) for l < LQ (1 for decode, up to 4 to verify drafts).
# W stays in the GGML Q4_0 block layout, 32 weights per 18 bytes (fp16 scale + 16 nibble bytes, 0.5625 B/weight). dequantization happens in
# registers, nothing of the weight is ever materialized in fp16. exact reference: w = (nibble - 8) * scale, accumulated in float.
from __future__ import annotations
import math
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import UOp, KernelInfo, AxisType
from tinygrad.tensor import Tensor

QK, BLK = 32, 18

def q4_0_quantize(w) -> "np.ndarray":
  # reference quantizer (numpy). w is (N, K) float, K % 32 == 0. returns uint8 (N, K//32, 18)
  import numpy as np
  n, k = w.shape
  assert k % QK == 0
  b = w.reshape(n, k // QK, QK).astype(np.float32)
  amax_idx = np.abs(b).argmax(-1)
  mx = np.take_along_axis(b, amax_idx[..., None], -1)[..., 0]
  d = (mx / -8.0).astype(np.float16)
  idd = np.where(d != 0, 1.0 / d.astype(np.float32), 0.0).astype(np.float32)
  q = np.clip(np.floor(b * idd[..., None] + 8.5), 0, 15).astype(np.uint8)
  out = np.empty((n, k // QK, BLK), np.uint8)
  out[..., 0:2] = d.view(np.uint8).reshape(n, k // QK, 2)
  out[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
  return out

def q4_0_dequantize(p) -> "np.ndarray":
  import numpy as np
  n, nb, _ = p.shape
  d = np.ascontiguousarray(p[..., :2]).view(np.float16).reshape(n, nb).astype(np.float32)
  lo, hi = (p[..., 2:] & 15).astype(np.float32) - 8, (p[..., 2:] >> 4).astype(np.float32) - 8
  return (np.concatenate([lo, hi], -1) * d[..., None]).reshape(n, nb * QK)

# one simdgroup owns R rows, its 32 lanes stride over the K/32 blocks of each row and reduce with simd_sum
def _msl(N:int, K:int, LQ:int, R:int, NSG:int) -> str:
  NB = K // QK
  code = f"""{{
  constexpr int N = {N}, K = {K}, NB = {NB}, LQ = {LQ}, R = {R}, NSG = {NSG};
  const int sg = @T@ / 32, lane = @T@ % 32;
  const int row0 = (@G@ * NSG + sg) * R;
  float acc[R][LQ];
  #pragma unroll
  for (int r = 0; r < R; r++) {{
    #pragma unroll
    for (int l = 0; l < LQ; l++) acc[r][l] = 0.f;
  }}
  for (int b = lane; b < NB; b += 32) {{
    #pragma unroll
    for (int r = 0; r < R; r++) {{
      if (row0 + r < N) {{
        device const ushort* p = (device const ushort*)(@W@ + ((row0 + r) * NB + b) * 18);
        const float d = float(as_type<half>(p[0]));
        float s[LQ];
        #pragma unroll
        for (int l = 0; l < LQ; l++) s[l] = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {{
          const ushort u = p[1 + j];
          const float q0 = float(u & 15) - 8.f, q1 = float((u >> 4) & 15) - 8.f, q2 = float((u >> 8) & 15) - 8.f, q3 = float(u >> 12) - 8.f;
          #pragma unroll
          for (int l = 0; l < LQ; l++) {{
            device const half2* xp = (device const half2*)(@X@ + l * K + b * 32);
            const float2 xa = float2(xp[j]), xb = float2(xp[8 + j]);
            s[l] += q0 * xa.x + q2 * xa.y + q1 * xb.x + q3 * xb.y;
          }}
        }}
        #pragma unroll
        for (int l = 0; l < LQ; l++) acc[r][l] += d * s[l];
      }}
    }}
  }}
  #pragma unroll
  for (int r = 0; r < R; r++) {{
    #pragma unroll
    for (int l = 0; l < LQ; l++) {{
      const float t = simd_sum(acc[r][l]);
      if (lane == 0 && row0 + r < N) @Y@[l * N + row0 + r] = half(t);
    }}
  }}
}}"""
  return code.replace("{", "{{").replace("}", "}}")

def _kernel(N:int, K:int, LQ:int, R:int, NSG:int):
  code = _msl(N, K, LQ, R, NSG)
  for i, t in enumerate(("@Y@", "@X@", "@W@", "@G@", "@T@")): code = code.replace(t, "{" + str(i) + "}")
  def fxn(Y:UOp, X:UOp, W:UOp) -> UOp:
    g = UOp.range(math.ceil(N / (R * NSG)), 0, AxisType.GLOBAL)
    lid = UOp.range(32 * NSG, 1, AxisType.LOCAL)
    y, x, w = Y.flatten(), X.flatten(), W.flatten()
    call = UOp.native(code, fmt=True).call(y.index(0), x.index(0), w.index(0), g, lid)
    return y.after(call.end(g, lid)).sink(arg=KernelInfo(name=f"q4_0_gemv_{LQ}_{N}_{K}_r{R}", opts_to_apply=()))
  return fxn

def q4_0_gemv(x:Tensor, wq:Tensor, N:int, R:int|None=None, NSG:int=4) -> Tensor:
  # x: (LQ, K) half, wq: uint8 packed (N * K/32 * 18,). returns (LQ, N) half
  LQ, K = x.shape
  if R is None: R = 1 if K >= 8192 else 2  # long rows already give every lane several blocks, short rows want two rows per simdgroup
  assert K % QK == 0 and 1 <= LQ <= 8 and x.dtype == dtypes.half and wq.dtype == dtypes.uint8
  out = Tensor.invalids(LQ, N, dtype=dtypes.half, device=x.device)
  return out.custom_kernel(x.contiguous(), wq.contiguous(), fxn=_kernel(N, K, LQ, R, NSG))[0]
