import unittest
import numpy as np
from tinygrad import Tensor
import math

class TestAbsZero(unittest.TestCase):
  def test_abs_neg_zero(self):
    t = Tensor([-0.0, 0.0, -3.5, 3.5])
    self.assertEqual(t.abs().numpy().view(np.uint32).tolist(), [0, 0, 0x40600000, 0x40600000])
    self.assertEqual(t.abs().reciprocal()[0].item(), math.inf)
    x = Tensor([-2.0, -0.0, 0.0, 2.0])
    np.testing.assert_equal(x.abs().sum().gradient(x)[0].numpy(), [-1.0, 0.0, 0.0, 1.0])
