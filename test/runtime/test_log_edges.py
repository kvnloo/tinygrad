import unittest
import numpy as np
from tinygrad import Tensor
from tinygrad import Device, dtypes
from tinygrad.helpers import Context

supported_dtypes = Device[Device.DEFAULT].renderer.supported_dtypes()

class TestLog2Exp2Edges(unittest.TestCase):
  def test_log2_negative_denormal(self):
    x = np.array([0x80000001, 0x80100000, 0x80200001, 0x807FFFFF], dtype=np.uint32).view(np.float32)
    if not (Tensor(x[:1]) < 0).item(): self.skipTest(f"{Device.DEFAULT} flushes denormals")
    for t in (0, 2):
      with Context(TRANSCENDENTAL=t): self.assertTrue(np.isnan(Tensor(x).log2().numpy()).all(), f"TRANSCENDENTAL={t}")

  @unittest.skipUnless(dtypes.float16 in supported_dtypes, f"no float16 on {Device.DEFAULT}")
  def test_log2_negative_denormal_f16(self):
    x = np.arange(0x8001, 0x8400, dtype=np.uint16).view(np.float16)
    for t in (0, 2):
      with Context(TRANSCENDENTAL=t): self.assertTrue(np.isnan(Tensor(x).log2().numpy()).all(), f"TRANSCENDENTAL={t}")

  @unittest.skipUnless(dtypes.float16 in supported_dtypes, f"no float16 on {Device.DEFAULT}")
  def test_exp2_f16_denormal(self):
    x = np.array([-22.015625, -23, -24, -25], dtype=np.float16)
    for t in (0, 2):
      with Context(TRANSCENDENTAL=t): self.assertEqual(Tensor(x).exp2().numpy().view(np.uint16).tolist(), [4, 2, 1, 0], f"TRANSCENDENTAL={t}")
  def test_log_signs_and_exp_neighbors(self):
    for mode in (0, 2):
      with Context(TRANSCENDENTAL=mode):
        for dt in (dtypes.float16, dtypes.float32, dtypes.bfloat16):
          if dt not in supported_dtypes: continue
          y = Tensor([0., -0., -1., -2.], dtype=dt).log2().float().numpy()
          assert np.isneginf(y[:2]).all() and np.isnan(y[2:]).all()
        x = np.array([-25.015625, -25., -24.984375], dtype=np.float16)
        np.testing.assert_equal(Tensor(x).exp2().numpy().view(np.uint16), [0, 0, 1])
