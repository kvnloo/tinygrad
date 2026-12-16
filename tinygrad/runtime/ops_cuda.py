from __future__ import annotations
import ctypes, functools, itertools, mmap, struct, time
from typing import Any, Callable
from tinygrad.helpers import DEBUG, DEV, getenv, to_name
from tinygrad.device import Device, Buffer, BufferStorage, BufferSpec, Allocator, Compiled, MMIOInterface, host_of
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo
from tinygrad.renderer.cstyle import CUDARenderer, NVCCRenderer
from tinygrad.renderer.ptx import PTXRenderer
from tinygrad.runtime.autogen import cuda
from tinygrad.runtime.support.compiler_cuda import pretty_ptx
from tinygrad.runtime.support.c import init_c_var, DLL
from tinygrad.codegen.hcq2 import ccall, layout_args, patch, make_program, get_call_kernel_args
if getenv("IOCTL"): import extra.nv_gpu_driver.nv_ioctl  # noqa: F401  # pylint: disable=unused-import
if DEV.target("CUDA").interface == "MOCK": import test.mockgpu.cuda.cuda  # noqa: F401  # pylint: disable=unused-import

def check(status:int):
  if status != 0: raise RuntimeError(f"CUDA Error {status}, {cuda.enum_cudaError_enum.get(status, 'unknown')}")

# *****************
# runtime

def cu_launch_kernel(ctx:str, call:UOp, prg:UOp) -> tuple:
  rows = layout_args(get_call_kernel_args(call, prg, (ctx,)), 48)
  buf = UOp.alloc((max([o + w.dtype.itemsize for o, w in rows], default=48),), dtypes.uint8, device=host_of(), name="kernargs")
  addr = buf.getaddr(host_of()) # [extra: buffer pointer, &args, buffer size, &size, end][size][args]
  hdr = layout_args([UOp.const(v, dtypes.uint64) if isinstance(v, int) else v
                     for v in (1, addr+48, 2, addr+40, Device.get_class(ctx).launch_end, buf.max_numel()-48)])
  func = (p:=make_program(prg, 8, ctx)).after(p.store(prg)).bitcast(dtypes.u64).index(0).load()
  global_size, local_size = prg.arg.launch_dims(call)
  return (cuda.cuLaunchKernel, func, *global_size, *local_size, 0, None, 0, patch(buf, hdr + rows).index(0))

pm_cuda = PatternMatcher([ # None is the stream
  (UPat(Ops.CALL, src=(UPat(Ops.PROGRAM, name="prg"),), name="call", allow_any_len=True), cu_launch_kernel),
  (UPat(Ops.CALL, src=(UPat(Ops.STORE, name="st"), UPat(name="dst"), UPat(name="src")), allow_any_len=True),
   lambda ctx, st, dst, src: (cuda.cuMemcpyAsync, dst.getaddr(ctx), src.getaddr(ctx), st.src[1].max_numel() * st.src[1].dtype.itemsize, None)),
  (UPat.var("sig").after(UPat(Ops.RANGE, name="r")).index(UPat.const(0)).load(name="x").backedge(UPat.var("r"), UPat.var("x") < UPat.var("val")),
   lambda ctx, sig, x, r, val: (cuda.cuStreamWaitValue32_v2, None, sig.getaddr(ctx), val.cast(dtypes.uint32), cuda.CU_STREAM_WAIT_VALUE_GEQ)),
  (UPat.var("sig").index(UPat.const(0)).store(UPat.var("val")),
   lambda ctx, sig, val: (cuda.cuStreamWriteValue32_v2, None, sig.getaddr(ctx), val.cast(dtypes.uint32), cuda.CU_STREAM_WRITE_VALUE_DEFAULT)),
  (UPat.native("timestamp").call(UPat.var("sig")), # [sig][stamp]
   lambda ctx, sig: (cuda.cuLaunchHostFunc, None, UOp.extern((1,), dtypes.uint64, ctx, "stamp").getaddr(host_of(ctx)),
                     sig[1:2].getaddr(ctx))),
])

@functools.cache
def _driver19(): # ccall links submit19/copy19 by symbol name from DLL._loaded_, so the shim is registered there
  check((lib:=DLL._loaded_.setdefault("o19", ctypes.CDLL(getenv("O19_LIB", "")))).init19())
  return lib

def cuda_submit(s:UOp, ccallfn:Callable[[Any, *tuple[UOp, ...]], UOp]=ccall) -> UOp:
  (call, *deps), q = s.src, s.src[0].src[1]
  rt_vars = UOp.param(0, dtypes.uint64, 3, q.device, name="rt_vars") # [ctx, compute stream, copy stream]
  h = ccallfn(cuda.cuCtxSetCurrent, rt_vars.index(0).load())
  ops = [x for c in call.body.src if (x:=pm_cuda.rewrite(c, ctx=q.device)) is not None]
  kernels = [i for i, op in enumerate(ops) if op[0] is cuda.cuLaunchKernel]
  runs = [[i for _, i in g] for _, g in itertools.groupby(enumerate(kernels), lambda x: x[1] - x[0])]
  segments = {i:(i-run[0], len(run)+(slot<<16)) for slot,run in enumerate(runs) for i in run}
  # the O19 shim drives a single context and aborts once a second CUDA device is open, so multi-GPU stays on the driver API
  o19 = getenv("O19_LIB", "") and q.device == "CUDA" and not any(d.startswith("CUDA:") for d in Device._opened_devices)
  for i, (fn, *args) in enumerate(ops):
    if o19 and i in kernels: fn, args = _driver19().submit19, [*args, *(segments[i] if len(runs) <= 16 else (0, 0))]
    if o19 and fn is cuda.cuMemcpyAsync: fn = _driver19().copy19
    stream = rt_vars.after(h).index(2 if q.arg.name.startswith("COPY") else 1).load() # the stream after the last call
    h = ccallfn(fn, *[stream if a is None else UOp.const(a, dtypes.uint64) if isinstance(a, int) else a for a in args])
  return h.sink(arg=KernelInfo(call.body.arg.name)).call(UOp.extern((3,), dtypes.uint64, q.device, "handles").after(*deps))

Compiled.pm_encode += PatternMatcher([
  (UPat.sink(arg=KernelInfo("cuda_compute_submit")).call(UPat()).after(allow_any_len=True, name="s"), cuda_submit),
  (UPat.sink(arg=KernelInfo("cuda_copy_submit")).call(UPat()).after(allow_any_len=True, name="s"), cuda_submit),
])

# *****************
# device

class CUDAAllocator(Allocator['CUDADevice']):
  _pins:dict[int, tuple[int, bool]] = {}  # host addr -> (live device mappings, registered by tinygrad)
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    check((api:=self.dev.api).cuCtxSetCurrent(self.dev.context))
    if options.external_ptr: return BufferStorage(options.external_ptr)
    if options.host or options.cpu_access:
      ptr = init_c_var(ctypes.c_void_p, lambda x: check(api.cuMemHostAlloc(ctypes.byref(x), size, 0))).value
      return BufferStorage(ptr, None, MMIOInterface(ptr, size))
    return BufferStorage(init_c_var(api.CUdeviceptr, lambda x: check(api.cuMemAlloc_v2(ctypes.byref(x), size))).value)

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.dev.synchronize()
    check((self.dev.api.cuMemFreeHost if options.host or options.cpu_access else self.dev.api.cuMemFree_v2)(storage.buf))

  def _map(self, buf:Buffer) -> BufferStorage:
    if buf.device.split(":")[0] == self.dev.device.split(":")[0]: return BufferStorage(buf._buf)
    if (host:=buf.get_storage().host) is None or host.addr % mmap.PAGESIZE: raise RuntimeError(f"{buf.device} memory is not page aligned host memory")
    check((api:=self.dev.api).cuCtxSetCurrent(self.dev.context))
    # pin once for every context (PORTABLE|DEVICEMAP), registering the same range again from another device fails with 712
    if (pin:=CUDAAllocator._pins.get(host.addr)) is None:
      if (st:=api.cuMemHostRegister_v2(host.addr, buf.nbytes, 3)) != cuda.CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED: check(st)
      pin = (0, st == cuda.CUDA_SUCCESS)  # only unregister what tinygrad registered
    CUDAAllocator._pins[host.addr] = (pin[0] + 1, pin[1])
    addr = init_c_var(api.CUdeviceptr, lambda x: check(api.cuMemHostGetDevicePointer_v2(ctypes.byref(x), host.addr, 0))).value
    return BufferStorage(addr, host.addr)
  def _unmap(self, mapping:BufferStorage):
    if (pin:=CUDAAllocator._pins.pop(mapping.meta, (0, False)))[0] > 1: CUDAAllocator._pins[mapping.meta] = (pin[0] - 1, pin[1])
    elif pin[1]: check(self.dev.api.cuMemHostUnregister(mapping.meta))
  def _offset(self, buf:int, size:int, offset:int) -> int: return buf + offset

class CUDADevice(Compiled):
  api:Any = cuda
  launch_end = 0 # CU_LAUNCH_PARAM_END
  renderers = [CUDARenderer, PTXRenderer, NVCCRenderer]

  def __init__(self, device:str=""):
    device_id = int(device.split(":")[1]) if ":" in device else 0
    check((api:=self.api).cuInit(0))
    self.cu_device = init_c_var(api.CUdevice, lambda x: check(api.cuDeviceGet(ctypes.byref(x), device_id)))
    self.context = init_c_var(api.CUcontext, lambda x: check(api.cuCtxCreate_v2(ctypes.byref(x), 0, self.cu_device)))
    check(api.cuCtxSetCurrent(self.context))  # unnecessary and harmless on CUDA, necessary on HIP (tested on ROCm 10.1)
    self.streams = [init_c_var(api.CUstream, lambda x: check(api.cuStreamCreate(ctypes.byref(x), cuda.CU_STREAM_NON_BLOCKING))) for _ in range(2)]
    super().__init__(device, CUDAAllocator(self), None, arch=self.get_arch(device_id))

    # [ctx, compute stream, copy stream], and the host function that writes a timestamp
    handles = Buffer(host_of(), 24, initial_value=b"".join(map(bytes, (self.context, *self.streams))))
    fn = cuda.CUhostFn(lambda slot: ctypes.memmove(slot, struct.pack("Q", time.perf_counter_ns()), 8))
    stamp = Buffer(host_of(), 8, opaque=BufferStorage(int.from_bytes(bytes(fn), "little"), fn))
    Compiled.link_bufs |= {to_name(self.device, "handles"): handles, to_name(self.device, "stamp"): stamp}
    Compiled.pm_link += PatternMatcher([(UPat(Ops.ALLOC, name="p").store(UPat(Ops.PROGRAM, name="prg")), lambda p, prg, d=self:
      p.store(UOp(Ops.BINARY, arg=d.function(prg.src[3].arg, prg.src[0].arg.function_name))) if p.device == d.device else None)])

  def get_arch(self, device_id:int) -> str:
    check(cuda.cuDeviceComputeCapability(ctypes.byref(major:=ctypes.c_int()), ctypes.byref(minor:=ctypes.c_int()), device_id))
    return f"sm_{major.value}{minor.value}"

  @functools.cache
  def function(self, lib:bytes, name:str) -> bytes:
    if DEBUG >= 5 and self.api is cuda: print("\n".join([f"{i+1:>3} {line}" for i, line in enumerate(pretty_ptx(lib.decode()).split("\n"))]))
    check(self.api.cuCtxSetCurrent(self.context))
    check(self.api.cuModuleLoadData(ctypes.byref(module:=self.api.CUmodule()), lib))
    check(self.api.cuModuleGetFunction(ctypes.byref(func:=self.api.CUfunction()), module, name.encode()))
    return bytes(func)

  def count(self) -> int: return init_c_var(ctypes.c_int, lambda x: check(self.api.cuDeviceGetCount(ctypes.byref(x)))).value

  def _wait_signal(self, sig:MMIOInterface|memoryview, value:int, timeout:int|None=None): # a fault raises here
    check(self.api.cuCtxSetCurrent(self.context))
    check(self.api.cuCtxSynchronize())
