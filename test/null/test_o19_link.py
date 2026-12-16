import unittest
from unittest import mock
from tinygrad.runtime import ops_cuda
from tinygrad.runtime.support.c import DLL

class TestO19Link(unittest.TestCase):
  def setUp(self): ops_cuda._driver19.cache_clear()
  def tearDown(self): ops_cuda._driver19.cache_clear()

  def test_shim_registered_for_ccall_linking(self):
    # submit programs built by ccall resolve submit19/copy19 by symbol name from DLL._loaded_, so the shim must be registered there
    fake = mock.Mock(spec=["init19", "submit19", "copy19"])
    fake.init19.return_value = 0
    with mock.patch.object(ops_cuda.ctypes, "CDLL", return_value=fake) as cdll, mock.patch.dict(DLL._loaded_):
      DLL._loaded_.pop("o19", None)
      self.assertIs(ops_cuda._driver19(), fake)
      self.assertIs(DLL._loaded_["o19"], fake)
      self.assertIs(ops_cuda._driver19(), fake)
      self.assertEqual(cdll.call_count, 1)
      fake.init19.assert_called_once_with()

  def test_init_failure_raises(self):
    fake = mock.Mock(spec=["init19"])
    fake.init19.return_value = 100
    with mock.patch.object(ops_cuda.ctypes, "CDLL", return_value=fake), mock.patch.dict(DLL._loaded_):
      with self.assertRaises(RuntimeError): ops_cuda._driver19()

if __name__ == "__main__":
  unittest.main()
