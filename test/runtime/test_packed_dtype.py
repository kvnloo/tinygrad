import unittest, numpy as np
from unittest import mock
from gguf import GGMLQuantizationType as G, dequantize, quantize
from tinygrad import Tensor, Device
from tinygrad.llm import packed
from tinygrad.llm.packed import Q4_0, Q8_0, MXFP4, unpack_lanes, e8m0_to_float
from tinygrad.llm.gguf import ggml_data_to_tensor

@unittest.skipIf(Device.DEFAULT == "NULL", "needs real values")
class _Base(unittest.TestCase): pass

FMTS = {G.Q4_0: Q4_0, G.Q8_0: Q8_0, G.MXFP4: MXFP4}

def pack_lanes(codes:np.ndarray, bits:int) -> np.ndarray:  # numpy inverse of unpack_lanes: lane-major, low lane first
  n, lanes = codes.shape[-1] * bits // 8, 8 // bits
  c = codes.reshape(*codes.shape[:-1], lanes, n).astype(np.uint8)
  return sum(c[..., i, :] << (i * bits) for i in range(lanes)).astype(np.uint8)

# Independent fixtures: bytes and expected values are spelled out by hand, no packer or lane helper involved.
# Q4_0: d=0.5 (f16 0x3800), byte i = lo i | hi (15-i)<<4. ggml: elems 0..15 are the low nibbles, 16..31 the high nibbles.
Q4_0_BLOCK = np.array([0x00, 0x38] + [i | (15 - i) << 4 for i in range(16)], dtype=np.uint8)
Q4_0_EXPECT = np.array([(i - 8) * 0.5 for i in range(16)] + [(15 - i - 8) * 0.5 for i in range(16)], dtype=np.float32)
# MXFP4: e8m0 128 -> scale 2^(128-128) = 1.0 (ggml folds the table's factor 2 into e8m0); codes lo=i, hi=15-i through the fp4 value table.
FP4 = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
MX_BLOCK = np.array([128] + [i | (15 - i) << 4 for i in range(16)], dtype=np.uint8)
MX_EXPECT = np.array([FP4[i] for i in range(16)] + [FP4[15 - i] for i in range(16)], dtype=np.float32)

def first_diff(got, want):
  got, want = np.asarray(got).ravel(), np.asarray(want).ravel()
  bad = np.flatnonzero(got != want)
  return None if len(bad) == 0 else (int(bad[0]), float(want[bad[0]]), float(got[bad[0]]))

class TestPackedLanes(_Base):
  def test_pack_unpack_roundtrip(self):
    rng = np.random.default_rng(0)
    for bits in (1, 2, 4):
      codes = rng.integers(0, 1 << bits, size=(5, 64), dtype=np.uint8)
      np.testing.assert_array_equal(unpack_lanes(Tensor(pack_lanes(codes, bits)), bits).numpy(), codes)
  def test_unpack_covers_all_codes(self):  # every 4-bit pair appears, so a dropped or merged lane cannot hide
    b = np.arange(256, dtype=np.uint8)
    out = unpack_lanes(Tensor(b), 4).numpy()
    np.testing.assert_array_equal(out[:256], b & 15)
    np.testing.assert_array_equal(out[256:], b >> 4)

class TestAsymmetricFixture(_Base):
  def _check(self, fmt, block, expect): return first_diff(fmt.decode(Tensor(block).reshape(1, -1)).numpy(), expect)
  def test_q4_0(self): self.assertIsNone(self._check(Q4_0, Q4_0_BLOCK, Q4_0_EXPECT))
  def test_mxfp4(self): self.assertIsNone(self._check(MXFP4, MX_BLOCK, MX_EXPECT))
  def test_reversed_lanes_are_caught(self):
    # swap the lane order inside the shared unpack: the same fixture must now fail, at element 0
    def swapped(t, bits):
      lanes = unpack_lanes(t, bits)
      n = lanes.shape[-1] // 2
      return lanes[..., n:].cat(lanes[..., :n], dim=-1)
    for fmt, block, expect in ((Q4_0, Q4_0_BLOCK, Q4_0_EXPECT), (MXFP4, MX_BLOCK, MX_EXPECT)):
      with mock.patch.object(packed, "unpack_lanes", swapped):
        d = self._check(fmt, block, expect)
      self.assertIsNotNone(d)
      idx, want, got = d
      self.assertEqual(idx, 0)
      self.assertNotEqual(want, got)
      print(f"reversed-lane mutant caught: first diff idx={idx} expected={want} observed={got}")

class TestPackedVsGguf(_Base):
  def test_matches_gguf_py_and_bespoke_path(self):
    rng = np.random.default_rng(1)
    for qt, fmt in FMTS.items():
      x = rng.standard_normal((6, 256)).astype(np.float32)
      raw = quantize(x, qt)
      blocks = raw.reshape(-1, fmt.nbytes)
      ref = dequantize(raw, qt).reshape(-1, fmt.block)
      np.testing.assert_array_equal(fmt.decode(Tensor(blocks)).numpy(), ref, err_msg=str(qt))
      np.testing.assert_array_equal(ggml_data_to_tensor(Tensor(raw.reshape(-1)), x.size, qt.value).numpy().reshape(-1, fmt.block), ref)
      self.assertLess(np.abs(ref.reshape(x.shape) - x).max(), {G.Q4_0: 1.0, G.Q8_0: 0.05, G.MXFP4: 2.0}[qt])  # quantization error bound
  def test_encode_roundtrip_codes(self):  # bytes -> decode -> requantize with gguf.py -> same bytes
    rng = np.random.default_rng(2)
    for qt, fmt in FMTS.items():
      raw = quantize(rng.standard_normal((4, 128)).astype(np.float32), qt)
      dec = fmt.decode(Tensor(raw.reshape(-1, fmt.nbytes))).numpy()
      np.testing.assert_array_equal(quantize(dec.reshape(4, 128), qt), raw, err_msg=str(qt))
  def test_e8m0_scale(self):  # ggml e8m0 -> half: 2^(e-128), including the two subnormals e=0,1
    e = np.arange(256, dtype=np.uint8)
    np.testing.assert_array_equal(e8m0_to_float(Tensor(e), "CPU").numpy(), np.ldexp(np.float32(1), e.astype(np.int32) - 128))

if __name__ == "__main__": unittest.main()
