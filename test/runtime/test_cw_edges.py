import unittest
import numpy as np
from tinygrad import Tensor
from tinygrad import Device
from tinygrad.helpers import Context
from test.runtime.sin_helpers import _steps

supported_dtypes = Device[Device.DEFAULT].renderer.supported_dtypes()

class TestSinCodyWaite(unittest.TestCase):
  # multiples of pi under 30 go through Cody-Waite, refs are correctly rounded
  def test_sin_f32_near_multiple_of_pi(self):
    cases = [(0x40490FDB, 0xB3BBBD2E), (0x40C90FDB, 0x343BBD2E), (0x41C90FDB, 0x353BBD2E)]
    x = np.array([c[0] for c in cases], dtype=np.uint32).view(np.float32)
    for t in (0, 2):
      with Context(TRANSCENDENTAL=t): got = Tensor(x).sin().numpy().view(np.uint32)
      for (xh, ref), g in zip(cases, got): self.assertLessEqual(_steps(g, ref, 32), 3, f"sin({xh:#x}) TRANSCENDENTAL={t} got {int(g):#x}")

  def test_midpoints(self):
    from tinygrad.codegen.decomp.transcendental import cody_waite_reduction
    for dt, points, expected in ((np.float16, [1.5703125, 26.6875], [0,8]), (np.float32, [1.570796251296997, 23.56194496154785], [0,8])):
      x = np.array(points, dtype=dt)
      r, q = cody_waite_reduction(Tensor(x).uop)
      np.testing.assert_equal(Tensor(q).numpy(), expected)
      np.testing.assert_equal(np.signbit(Tensor(r).numpy()), [False,dt == np.float32])
