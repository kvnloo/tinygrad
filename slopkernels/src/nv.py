# NVIDIA (sm_80/sm_89) kernels as pure UOp builders: no native code, so every kernel renders via CUDARenderer and runs in the PYTHON emulator
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops

def _reg(shape:tuple, value:float, *deps:UOp) -> UOp:
  ret = UOp.alloc(shape, dtypes.float, addrspace=AddrSpace.REG)
  return ret.after((ret.after(*deps) if deps else ret).store(ret.const_like(value)))

# ******** GGUF Q8_0 gemv: R rows/CTA (one warp per row), lane-strided K, LDS cross-lane reduce ********

def _gemv(out:UOp, x:UOp, dot, *, k_iters:UOp, out_features:UOp, tokens:UOp, rows:int, name:str) -> UOp:
  rb, lane, wr = UOp.range(out_features // rows, 0, AxisType.GLOBAL), UOp.range(32, 1, AxisType.LOCAL), UOp.range(rows, 2, AxisType.LOCAL)
  row, acc, i_r, t_r = rb * rows + wr, _reg((tokens,), 0.0), UOp.range(k_iters, 3), UOp.range(tokens, 4)
  upd = acc[t_r].store(acc.after(i_r)[t_r].load() + dot(row, i_r * 32 + lane, t_r)).end(t_r, i_r)
  lds, t_s = UOp.alloc((rows, tokens, 32), dtypes.float32, addrspace=AddrSpace.LOCAL), UOp.range(tokens, 6)
  lds_r = lds.after(lds[wr, t_s, lane].store(acc.after(upd)[t_s].load()).end(t_s).barrier())
  t_o, kr = UOp.range(tokens, 7), UOp.range(32, 8)
  return out[t_o, row.valid(lane.eq(0))].store(lds_r[wr, t_o, kr].load().reduce(kr, arg=(Ops.ADD, 0)).cast(out.dtype)).end(
    t_o, wr, lane, rb).sink(arg=KernelInfo(name=name, opts_to_apply=()))

# GGUF Q8_0 block = 34 B = 17 u16 words: word 0 is the f16 scale d, words 1..16 hold 32 int8 quants (little endian); y = d * q
def _s8(v:UOp) -> UOp: return v.cast(dtypes.uint8).bitcast(dtypes.int8).cast(dtypes.float32)

def nv_q8_0_gemv_kernel(out:UOp, raw:UOp, x:UOp, *, k_iters:UOp, out_features:UOp, tokens:UOp, rows:int=4) -> UOp:
  w16, nb = raw.bitcast(dtypes.uint16), k_iters * 32
  def dot(row:UOp, blk:UOp, t_r:UOp) -> UOp:
    base, u = (row * nb + blk) * 17, UOp.range(16, 5, AxisType.UPCAST)
    q = w16[base + 1 + u].load()
    xv = x[t_r, blk * 32 + 2 * u].load().float(), x[t_r, blk * 32 + 2 * u + 1].load().float()
    s = (_s8(q & 0xff) * xv[0] + _s8(q >> 8) * xv[1]).reduce(u, arg=(Ops.ADD, 0))
    return w16[base].load().bitcast(dtypes.half).float() * s
  return _gemv(out, x, dot, k_iters=k_iters, out_features=out_features, tokens=tokens, rows=rows, name="nv_q8_0_gemv")

# ******** f16/bf16 tensor-core GEMM: 64x64x32 CTA tile, 2x4 warps of 32x16, mma.m16n8k16 (fp32 acc), padded LDS tiles ********
# PTX m16n8k16 fragments: g=lane>>2, t=lane&3; A elem e -> (g+8*(e>>1&1), 2t+(e&1)+8*(e>>2)); B elem e -> (k=2t+(e&1)+8*(e>>1), n=g);
# C elem e -> (g+8*(e>>1), 2t+(e&1)) -- matches tinygrad/renderer/tc.py mma() and the PYTHON emulator
BM, BN, BK, PAD, NTH = 64, 64, 32, 8, 256

def _ld_tile(lds:UOp, src:UOp, r0:UOp, k0:UOp, tid:UOp, rows:int, rid:int, *deps:UOp) -> UOp:
  r, u = UOp.range(rows * BK // 8 // NTH, rid, AxisType.UPCAST), UOp.range(8, rid + 1, AxisType.UPCAST)
  v = tid + r * NTH
  row, c8 = v // (BK // 8), (v % (BK // 8)) * 8
  return lds.after(*deps)[row, c8 + u].store(src[r0 + row, k0 + c8 + u].load()).end(u, r)

def nv_gemm_kernel(out:UOp, x:UOp, w:UOp, *, m_tiles:UOp, n_tiles:UOp, k_iters:UOp) -> UOp:
  dt = x.dtype
  bn, bm = UOp.range(n_tiles, 0, AxisType.GLOBAL), UOp.range(m_tiles, 1, AxisType.GLOBAL)
  lane, wid = UOp.range(32, 2, AxisType.LOCAL), UOp.range(NTH // 32, 3, AxisType.LOCAL)
  tid, g, t, wm, wn = wid * 32 + lane, lane // 4, lane % 4, wid // 4, wid % 4
  acc, kt = _reg((2, 2, 4), 0.0), UOp.range(k_iters, 4)
  a_lds, b_lds = UOp.alloc((BM, BK + PAD), dt, addrspace=AddrSpace.LOCAL), UOp.alloc((BN, BK + PAD), dt, addrspace=AddrSpace.LOCAL)
  ld = UOp.group(_ld_tile(a_lds, x, bm * BM, kt * BK, tid, BM, 20, kt), _ld_tile(b_lds, w, bn * BN, kt * BK, tid, BN, 22, kt)).barrier()
  a_r, b_r, kk = a_lds.after(ld), b_lds.after(ld), UOp.range(BK // 16, 5)
  i, j = UOp.range(2, 6, AxisType.UPCAST), UOp.range(2, 7, AxisType.UPCAST)
  a0, a1, a2 = (UOp.range(2, 12 + n, AxisType.UPCAST) for n in range(3))
  acc_r, k0 = acc.after(kk), kk * 16 + 2 * t
  # contracted fragment index (row-major over the listed axes): A e=4*a0+2*a1+a2, B/C e=2*a0+a1
  afr = a_r[wm * 32 + i * 16 + g + 8 * a1, k0 + a2 + 8 * a0].load()
  bfr = b_r[wn * 16 + j * 8 + g, k0 + a1 + 8 * a0].load()
  # every operand lists all three axes (size 1 where unused) so the contracted operands keep the same rank and broadcast over (i, j)
  ax = ((a0.arg, 2), (a1.arg, 2))
  c = UOp.wmma(afr, bfr, UOp.const((0.0,) * 4, dtypes.float), (8, 16, 16), 32,
               tc_upcast_axes=(ax + ((a2.arg, 2),), ax + ((a2.arg, 1),), ax + ((a2.arg, 1),)))
  e = a0 * 2 + a1
  # WMMA carries its (pre-expansion) vec4 shape until expand_wmma unrolls it over (a0, a1): build add/store without broadcasting
  upd = UOp(Ops.STORE, src=(acc[i, j, e], UOp(Ops.ADD, src=(c, acc_r[i, j, e].load())))).end(a2, a0, a1, i, j).end(kk).barrier().end(kt)
  fin, io, jo, e0, e1 = acc.after(upd), UOp.range(2, 8, AxisType.UPCAST), UOp.range(2, 9, AxisType.UPCAST), UOp.range(2, 10, AxisType.UPCAST), \
    UOp.range(2, 11, AxisType.UPCAST)
  st = out[bm * BM + wm * 32 + io * 16 + g + 8 * e0, bn * BN + wn * 16 + jo * 8 + 2 * t + e1].store(fin[io, jo, e0 * 2 + e1].load().cast(out.dtype))
  return st.end(e1, e0, jo, io).end(lane, wid, bm, bn).sink(arg=KernelInfo(name="nv_gemm", opts_to_apply=()))

# ******** split-KV GQA flash decode partials (T=1, causal); online softmax in f32 (exp2 domain) ********
# CTA = (b*H + q_head, chunk); D threads; q head h reads kv head h // G. Per D-key tile: thread j scores key j -> LDS; every thread derives
# the tile max; thread j writes p_j -> LDS; thread d accumulates sum_j p_j * v[j, d]. Keys >= valid_kv_len are masked (p = 0, loads gated).
# out[b, h, c] = (acc[0:D], m, l) per chunk; the caller merges chunks: sum_c 2^(m_c - M) acc_c / sum_c 2^(m_c - M) l_c
LOG2E = 1.4426950408889634

def nv_flash_decode_kernel(out:UOp, q:UOp, kv:UOp, *, kv_len:UOp, B:UOp, H_KV:UOp, C:UOp, G:UOp, D:int=128) -> UOp:
  H = H_KV * G
  bh, c, tid = UOp.range(B * H, 0, AxisType.GLOBAL), UOp.range(C, 1, AxisType.GLOBAL), UOp.range(D, 2, AxisType.LOCAL)
  b, h = bh // H, bh % H
  hk, cs = h // G, ((kv_len + C - 1) // C + (D - 1)) // D * D
  s_lds, p_lds = UOp.alloc((D,), dtypes.float32, addrspace=AddrSpace.LOCAL), UOp.alloc((D,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  m, la, it = _reg((1,), -1e30), _reg((2,), 0.0), UOp.range(cs // D, 3)  # la = (acc, l)
  k0 = c * cs + it * D
  key = k0 + tid
  ok = key < kv_len
  dr, u = UOp.range(D // 8, 4), UOp.range(8, 5, AxisType.UPCAST)
  s = (q[b, h, 0, dr * 8 + u].load().float() * kv[0, b, hk, key.valid(ok), dr * 8 + u].load().float()).reduce(dr, u, arg=(Ops.ADD, 0))
  s_r, j = s_lds.after(s_lds.after(it)[tid].store(ok.where(s * (LOG2E / D ** 0.5), -1e30)).barrier()), UOp.range(D, 6)
  m_o = m.after(it)[0].load()
  m_n = m_o.maximum(s_r[j].load().reduce(j, arg=(Ops.MAX, 0)))
  p_r, jj, jl = p_lds.after(p_lds[tid].store(ok.where((s_r[tid].load() - m_n).exp2(), 0.0)).barrier()), UOp.range(D, 7), UOp.range(D, 8)
  vkey, corr, la_o = k0 + jj, (m_o - m_n).exp2(), la.after(it)
  pv = (p_r[jj].load() * kv[1, b, hk, vkey.valid(vkey < kv_len), tid].load().float()).reduce(jj, arg=(Ops.ADD, 0))
  upd = UOp.group(la[0].store(la_o[0].load() * corr + pv), la[1].store(la_o[1].load() * corr + p_r[jl].load().reduce(jl, arg=(Ops.ADD, 0))))
  loop = m.after(upd)[0].store(m_n).end(it)
  la_f = la.after(loop)
  st = UOp.group(out[b, h, c, tid].store(la_f[0].load()),
                 out[b, h, c, (tid + D).valid(tid < 2)].store(tid.eq(0).where(m.after(loop)[0].load(), la_f[1].load())))
  return st.end(tid, c, bh).sink(arg=KernelInfo(name="nv_flash_decode", opts_to_apply=()))
