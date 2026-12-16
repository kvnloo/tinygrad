import unittest
import numpy as np
from tinygrad import Tensor
from tinygrad import Device, dtypes
from tinygrad.helpers import Context
from test.runtime.sin_helpers import _steps

supported_dtypes = Device[Device.DEFAULT].renderer.supported_dtypes()

class TestSinLargeReduction(unittest.TestCase):
  # big arguments go through Payne-Hanek, refs are correctly rounded
  def test_sin_f32_large(self):
    cases = [(0x67098498, 0x337BF026), (0xE7098498, 0xB37BF026), (0x5D07BCD0, 0x33642CFE), (0x6B9976F1, 0x335E3BDF),
             (0x71F9BE45, 0x335DEEA9), (0x7F3DCDA0, 0x3346A3DD), (0xFF3DCDA0, 0xB346A3DD), (0x7F7FFFFF, 0xBF0599B3), (0x44FCE5F1, 0x330FD1DE)]
    x = np.array([c[0] for c in cases], dtype=np.uint32).view(np.float32)
    for t in (0, 2):
      with Context(TRANSCENDENTAL=t): got = Tensor(x).sin().numpy().view(np.uint32)
      for (xh, ref), g in zip(cases, got): self.assertLessEqual(_steps(g, ref, 32), 3, f"sin({xh:#x}) TRANSCENDENTAL={t} got {int(g):#x}")

  @unittest.skipUnless(dtypes.float16 in supported_dtypes, f"no float16 on {Device.DEFAULT}")
  def test_sin_f16_large(self):
    cases = [(0x52AD, 0x12C2), (0xD2AD, 0x92C2), (0x6D8C, 0x0FE7), (0x6C29, 0x0DED), (0x6AEF, 0x0CF0)]
    x = np.array([c[0] for c in cases], dtype=np.uint16).view(np.float16)
    for t in (0, 2):
      with Context(TRANSCENDENTAL=t): got = Tensor(x).sin().numpy().view(np.uint16)
      for (xh, ref), g in zip(cases, got): self.assertLessEqual(_steps(g, ref, 16), 2, f"sin({xh:#x}) TRANSCENDENTAL={t} got {int(g):#x}")
