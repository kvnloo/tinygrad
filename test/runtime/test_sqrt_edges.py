import unittest
import numpy as np
from tinygrad import Tensor
import math
from tinygrad import Device, dtypes
from tinygrad.helpers import Context

supported_dtypes = Device[Device.DEFAULT].renderer.supported_dtypes()

class TestSqrtNegInf(unittest.TestCase):
  def test_sqrt_neg_inf(self):
    for dt in [d for d in (dtypes.float32, dtypes.float16) if d in supported_dtypes]:
      for t in (0, 2):
        with Context(TRANSCENDENTAL=t):
          edge = Tensor([-0., math.nan], dtype=dt).sqrt().numpy()
          assert np.signbit(edge[0]) and edge[0] == 0 and np.isnan(edge[1])
          got = Tensor([-math.inf, -1.0, 0.0, 4.0, math.inf], dtype=dt).sqrt().numpy()
          # pow(-inf, 0.25) is +inf in IEEE 754, only sqrt is nan
          self.assertEqual(Tensor([-math.inf], dtype=dt).pow(0.25).item(), math.inf)
        self.assertTrue(np.isnan(got[:2]).all(), f"{dt} TRANSCENDENTAL={t} got {got}")
        np.testing.assert_allclose(got[2:], [0.0, 2.0, math.inf])
