import ctypes, mmap, unittest
from types import SimpleNamespace
from tinygrad.runtime.autogen import cuda
from tinygrad.runtime.ops_cuda import CUDAAllocator

class FakeDriver:
  # one process-wide pin table like the real driver: a second register of a pinned range returns 712, unregistering an unpinned one 713
  CUdeviceptr = ctypes.c_uint64
  def __init__(self): self.pinned, self.calls = set(), []
  def cuCtxSetCurrent(self, ctx): return cuda.CUDA_SUCCESS
  def cuMemHostRegister_v2(self, addr, size, flags):
    self.calls.append(("register", addr, flags))
    if addr in self.pinned: return cuda.CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED
    self.pinned.add(addr)
    return cuda.CUDA_SUCCESS
  def cuMemHostGetDevicePointer_v2(self, ptr, addr, flags):
    ptr._obj.value = addr
    return cuda.CUDA_SUCCESS
  def cuMemHostUnregister(self, addr):
    self.calls.append(("unregister", addr))
    if addr not in self.pinned: return cuda.CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED
    self.pinned.remove(addr)
    return cuda.CUDA_SUCCESS

ADDR = 16 * mmap.PAGESIZE
def host_buf(addr=ADDR): return SimpleNamespace(device="CPU", nbytes=4096, get_storage=lambda: SimpleNamespace(host=SimpleNamespace(addr=addr)))

class TestCUDAHostRegister(unittest.TestCase):
  def setUp(self):
    CUDAAllocator._pins.clear()
    self.drv = FakeDriver()
    self.allocs = [CUDAAllocator(SimpleNamespace(api=self.drv, context=i, device=f"CUDA:{i}")) for i in range(4)]
  def regs(self): return [c for c in self.drv.calls if c[0] == "register"]
  def unregs(self): return [c for c in self.drv.calls if c[0] == "unregister"]

  def test_shared_host_buffer_registers_once(self):
    maps = [a._map(host_buf()) for a in self.allocs]
    self.assertEqual(self.regs(), [("register", ADDR, 3)])  # portable + devicemap, so every context gets a device pointer
    self.assertEqual([m.buf for m in maps], [ADDR] * 4)
    for a, m in zip(self.allocs[:-1], maps[:-1]): a._unmap(m)
    self.assertEqual(self.unregs(), [])
    self.assertIn(ADDR, self.drv.pinned)
    self.allocs[-1]._unmap(maps[-1])
    self.assertEqual(self.unregs(), [("unregister", ADDR)])
    self.assertEqual(self.drv.pinned, set())

  def test_unmap_order_does_not_matter(self):
    maps = [a._map(host_buf()) for a in self.allocs[:2]]
    self.allocs[0]._unmap(maps[0])
    self.allocs[1]._unmap(maps[1])
    self.assertEqual(len(self.unregs()), 1)

  def test_pinned_elsewhere_stays_pinned(self):
    self.drv.pinned.add(ADDR)  # e.g. registered by another library in this process
    maps = [a._map(host_buf()) for a in self.allocs[:2]]
    for a, m in zip(self.allocs[:2], maps): a._unmap(m)
    self.assertEqual(self.unregs(), [])
    self.assertIn(ADDR, self.drv.pinned)

  def test_register_again_after_release(self):
    for _ in range(2): self.allocs[1]._unmap(self.allocs[1]._map(host_buf()))
    self.assertEqual(len(self.regs()), 2)
    self.assertEqual(len(self.unregs()), 2)
    self.assertEqual(CUDAAllocator._pins, {})

  def test_same_device_mapping_is_not_pinned(self):
    m = self.allocs[0]._map(SimpleNamespace(device="CUDA:1", _buf=1234))
    self.allocs[0]._unmap(m)
    self.assertEqual(self.drv.calls, [])

if __name__ == "__main__":
  unittest.main()
