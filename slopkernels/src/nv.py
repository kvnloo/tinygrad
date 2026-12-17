# NVIDIA (sm_80/sm_89) kernels as pure UOp builders: no native code, so every kernel renders via CUDARenderer and runs in the PYTHON emulator
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops

GL, LO, UP, ADD = AxisType.GLOBAL, AxisType.LOCAL, AxisType.UPCAST, (Ops.ADD, 0)

def _reg(shape:tuple, value:float, *deps:UOp) -> UOp:
  ret = UOp.alloc(shape, dtypes.float, addrspace=AddrSpace.REG)
  return ret.after((ret.after(*deps) if deps else ret).store(ret.const_like(value)))

def _lds(*shape:int|UOp, dt=dtypes.float32) -> UOp: return UOp.alloc(shape, dt, addrspace=AddrSpace.LOCAL)
# f16 from bits [sh, sh+16) of a u32 word (16 B uint4 loads coalesce only for 32-bit types); int8 from the low byte of v
def _h(w:UOp, sh) -> UOp: return ((w >> sh) & 0xffff).cast(dtypes.uint16).bitcast(dtypes.half).float()
def _s8(v:UOp) -> UOp: return (v & 0xff).cast(dtypes.uint8).bitcast(dtypes.int8).cast(dtypes.float32)

# ******** M<16 gemv: CTA = 32 lanes x nb warps; the reduce over a LOCAL range lowers to an LDS stage + barrier (fix_group_for_reduce) ********
# q8: lane = row, warp = K split (the x loads broadcast across the warp); else: warp = row, lane = K slice (coalesced 512 B rows)
def _gemv(out:UOp, dot, *, n_rb:UOp, nb:int, k_iters:UOp, tokens:UOp, q8:bool, name:str) -> UOp:
  rb, a, bw, t, it = UOp.range(n_rb, 0, GL), UOp.range(32, 1, LO), UOp.range(nb, 2, LO), UOp.range(tokens, 3), UOp.range(k_iters, 4)
  red = dot(row := rb * (32 if q8 else nb) + (a if q8 else bw), bw * k_iters + it if q8 else it * 32 + a, t).reduce(it, bw if q8 else a, arg=ADD)
  return out[t, row].store(red).end(t, bw, a, rb).sink(arg=KernelInfo(name=name, opts_to_apply=()))

# GGUF Q8_0: 34 B blocks (f16 scale d + 32 int8, y = d*q); a thread reads one 8-block superblock (272 B = 17 uint4) per step
def nv_q8_0_gemv_kernel(out:UOp, raw:UOp, x:UOp, *, k_iters:UOp, out_features:UOp, tokens:UOp, nb:int=8) -> UOp:
  w = raw.bitcast(dtypes.uint32)
  def dot(row:UOp, sb:UOp, t_r:UOp) -> UOp:
    base, b, i = (row * k_iters * nb + sb) * 68, UOp.range(8, 5, UP), UOp.range(32, 6, UP)
    n = b * 34 + 2 + i
    s = (_s8(w[base + n // 4].load() >> (n % 4 * 8)) * x[t_r, sb * 256 + b * 32 + i].load()).reduce(i, arg=ADD)
    return (_h(w[base + b * 17 // 2].load(), b % 2 * 16) * s).reduce(b, arg=ADD)
  return _gemv(out, dot, n_rb=out_features // 32, nb=nb, k_iters=k_iters, tokens=tokens, q8=True, name="nv_q8_0_gemv")

# dense f16 weights: each lane reads 8 halves per step (2x half4, 256 B per warp instruction)
def nv_f16_gemv_kernel(out:UOp, w:UOp, x:UOp, *, k_iters:UOp, out_features:UOp, tokens:UOp, nb:int=8) -> UOp:
  def dot(row:UOp, c:UOp, t:UOp) -> UOp:
    u = UOp.range(8, 5, UP)
    return (w[row * k_iters * 256 + c * 8 + u].load().float() * x[t, c * 8 + u].load().float()).reduce(u, arg=ADD)
  return _gemv(out, dot, n_rb=out_features // nb, nb=nb, k_iters=k_iters, tokens=tokens, q8=False, name="nv_f16_gemv")

# ******** f16 tensor-core GEMM: 128x128x32 CTA tile, 2x4 warps of 64x32, mma.m16n8k16 (fp32 acc), padded LDS tiles ********
# PTX m16n8k16 fragments: g=lane>>2, t=lane&3; A elem e -> (g+8*(e>>1&1), 2t+(e&1)+8*(e>>2)); B elem e -> (k=2t+(e&1)+8*(e>>1), n=g);
# C elem e -> (g+8*(e>>1), 2t+(e&1)) -- matches tinygrad/renderer/tc.py mma() and the PYTHON emulator
BM, BK, PAD, NTH = 128, 32, 8, 256

def _ld_tiles(tiles, k0:UOp, tid:UOp, *deps:UOp) -> UOp:
  r, u = UOp.range(BM * BK // 8 // NTH, 20, UP), UOp.range(8, 21, UP)
  v = tid + r * NTH
  row, c8 = v // (BK // 8), (v % (BK // 8)) * 8
  return UOp.group(*(l.after(*deps)[row, c8 + u].store(s[r0 + row, k0 + c8 + u].load()) for l, s, r0 in tiles)).end(u, r)

def nv_gemm_kernel(out:UOp, x:UOp, w:UOp, *, m_tiles:UOp, n_tiles:UOp, k_iters:UOp) -> UOp:
  bn, bm = UOp.range(n_tiles, 0, GL), UOp.range(m_tiles, 1, GL)
  lane, wid = UOp.range(32, 2, LO), UOp.range(NTH // 32, 3, LO)
  tid, g, t, wm, wn = wid * 32 + lane, lane // 4, lane % 4, wid // 4, wid % 4
  acc, kt = _reg((4, 4, 4), 0.0), UOp.range(k_iters, 4)
  a_lds, b_lds = _lds(BM, BK + PAD, dt=x.dtype), _lds(BM, BK + PAD, dt=x.dtype)
  ld = _ld_tiles(((a_lds, x, bm * BM), (b_lds, w, bn * BM)), kt * BK, tid, kt).barrier()
  a_r, b_r, kk = a_lds.after(ld), b_lds.after(ld), UOp.range(BK // 16, 5)
  i, j = UOp.range(4, 6, UP), UOp.range(4, 7, UP)
  a0, a1, a2 = (UOp.range(2, 12 + n, UP) for n in range(3))
  acc_r, k0 = acc.after(kk), kk * 16 + 2 * t
  # contracted fragment index (row-major over the listed axes): A e=4*a0+2*a1+a2, B/C e=2*a0+a1
  afr = a_r[wm * 64 + i * 16 + g + 8 * a1, k0 + a2 + 8 * a0].load()
  bfr = b_r[wn * 32 + j * 8 + g, k0 + a1 + 8 * a0].load()
  # every operand lists all three axes (size 1 where unused) so the contracted operands keep the same rank and broadcast over (i, j)
  ax = ((a0.arg, 2), (a1.arg, 2))
  c = UOp.wmma(afr, bfr, UOp.const((0.0,) * 4, dtypes.float), (8, 16, 16), 32,
               tc_upcast_axes=(ax + ((a2.arg, 2),), ax + ((a2.arg, 1),), ax + ((a2.arg, 1),)))
  e = a0 * 2 + a1
  # WMMA carries its (pre-expansion) vec4 shape until expand_wmma unrolls it over (a0, a1): build add/store without broadcasting
  upd = UOp(Ops.STORE, src=(acc[i, j, e], UOp(Ops.ADD, src=(c, acc_r[i, j, e].load())))).end(a2, a0, a1, i, j).end(kk).barrier().end(kt)
  fin, io, jo, e0, e1 = acc.after(upd), *(UOp.range(n, 8 + k, UP) for k, n in enumerate((4, 4, 2, 2)))
  st = out[bm * BM + wm * 64 + io * 16 + g + 8 * e0, bn * BM + wn * 32 + jo * 8 + 2 * t + e1].store(fin[io, jo, e0 * 2 + e1].load())
  return st.end(e1, e0, jo, io).end(lane, wid, bm, bn).sink(arg=KernelInfo(name="nv_gemm", opts_to_apply=()))

# ******** split-KV GQA flash decode partials (T=1, causal); online softmax in f32 (exp2 domain) ********
# CTA = (b, kv head, chunk) serves all G query heads (KV read once per CTA); D threads; per D-key tile: thread j scores key j for the G heads
# -> LDS, every thread derives the G tile maxima, rescales its (acc, l) and accumulates sum_j 2^(s_j - m) v[j, tid].
# out[b, h, c] = (acc[0:D], m, l) per chunk; the caller merges chunks: sum_c 2^(m_c - M) acc_c / sum_c 2^(m_c - M) l_c
def nv_flash_decode_kernel(out:UOp, q:UOp, kv:UOp, *, kv_len:UOp, B:UOp, H_KV:UOp, C:UOp, G:UOp, D:int=128) -> UOp:
  bk, c, tid = UOp.range(B * H_KV, 0, GL), UOp.range(C, 1, GL), UOp.range(D, 2, LO)
  b, hk, cs = bk // H_KV, bk % H_KV, (kv_len + C * D - 1) // (C * D) * D
  s_l, r, it, g, dr, u = _lds(G, D), _reg((3, G), 0.0), UOp.range(cs // D, 3), UOp.range(G, 4), UOp.range(D // 8, 5), UOp.range(8, 6, UP)
  k0 = c * cs + it * D
  ok, d = k0 + tid < kv_len, dr * 8 + u
  sc = (q[b, hk * G + g, 0, d].load().float() * kv[0, b, hk, (k0 + tid).valid(ok), d].load().float()).reduce(dr, u, arg=ADD)
  s_r = s_l.after(s_l[g, tid].store(ok.where(sc * (1.4426950408889634 / D ** 0.5), -1e30)).end(g).barrier())
  # r = (acc, m, l), m from 0 (any reference offset is exact; only logits < -126 in log2 units underflow, masked scores -1e30 give p=0);
  # per head g3: new max m_n,
  # acc = acc 2^(m - m_n) + sum_j p_j v[j, tid], l = l 2^(m - m_n) + sum_j p_j with p_j = 2^(s_j - m_n)
  g3, j, jj, ra = UOp.range(G, 7), UOp.range(D, 8), UOp.range(D, 9), r.after(it)
  m_o, vk = ra[1, g3].load(), k0 + jj
  m_n, ov = m_o.maximum(s_r[g3, j].load().reduce(j, arg=(Ops.MAX, 0))), vk < kv_len
  corr, p = (m_o - m_n).exp2(), (s_r[g3, jj].load() - m_n).exp2()
  pv = UOp.group(r[0, g3].store(ra[0, g3].load() * corr + (p * kv[1, b, hk, vk.valid(ov), tid].load().float()).reduce(jj, arg=ADD)),
                 r[2, g3].store(ra[2, g3].load() * corr + p.reduce(jj, arg=ADD)), r[1, g3].store(m_n)).end(g3).barrier().end(it)
  g5, rf, v = UOp.range(G, 11), r.after(pv), tid.valid(tid < 2)
  h = hk * G + g5
  st = UOp.group(out[b, h, c, tid].store(rf[0, g5].load()), out[b, h, c, v + D].store(rf[v + 1, g5].load()))
  return st.end(g5, tid, c, bk).sink(arg=KernelInfo(name="nv_flash_decode", opts_to_apply=()))
