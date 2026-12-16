from __future__ import annotations
import weakref, ctypes, glob, math, time, functools
from typing import Any, NamedTuple
from tinygrad.helpers import getenv, NO_MEMORY_PLANNER
from tinygrad.device import Compiled, Allocator, Program, BufferSpec, BufferStorage
from tinygrad.renderer.stablehlo import StableHLORenderer
from tinygrad.runtime.autogen import pjrt as P

PT = {'i1':1, 'i8':2, 'i16':3, 'i32':4, 'i64':5, 'ui8':6, 'ui16':7, 'ui32':8, 'ui64':9, 'f16':10, 'f32':11, 'bf16':13}  # PJRT_Buffer_Type
SZ = {'i1':1, 'i8':1, 'i16':2, 'i32':4, 'i64':8, 'ui8':1, 'ui16':2, 'ui32':4, 'ui64':8, 'f16':2, 'f32':4, 'bf16':2}
OPTS = bytes.fromhex("1a0f08ffffffffffffffffff0120012801")  # CompileOptionsProto{build_options{device_ordinal=-1,num_replicas=1,num_partitions=1}}
PORTABLE = OPTS + b"\x20\x01"  # + compile_portable_executable: with more than one chip, one executable runs on whichever chip execute names
FN = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)

VP, SZT = ctypes.c_void_p, ctypes.c_size_t
class MLT(ctypes.Structure): _fields_ = [("struct_size", SZT), ("ext", VP), ("m2m", VP), ("m2m_n", SZT), ("td", VP), ("tds", VP), ("nt", SZT)]
class MemLayout(ctypes.Structure): _fields_ = [("struct_size", SZT), ("ext", VP), ("tiled", MLT), ("type", ctypes.c_int)]  # union elided by autogen

class PJRT:  # the PJRT C API of libtpu.so straight through ctypes: no JAX, no XLA python
  def __init__(self, path:str|None=None):
    path = path or getenv("TPU_LIBRARY_PATH", "") or next(iter(glob.glob("/opt/libtpu_pip/libtpu/libtpu.so") +
                                                            glob.glob("/usr/**/libtpu.so", recursive=True)), "")
    lib = ctypes.CDLL(path); lib.GetPjrtApi.restype = ctypes.c_void_p; self.api = P.PJRT_Api.from_address(lib.GetPjrtApi())  # noqa: E702
    try: self.call("PJRT_Plugin_Initialize", P.PJRT_Plugin_Initialize_Args)
    except RuntimeError: pass
    self.client = self.call("PJRT_Client_Create", P.PJRT_Client_Create_Args).client
    a = self.call("PJRT_Client_AddressableDevices", P.PJRT_Client_AddressableDevices_Args, client=self.client)
    self.devs = ctypes.cast(a.addressable_devices, ctypes.POINTER(ctypes.c_void_p))[:a.num_addressable_devices]
    self.portable = len(self.devs) > 1  # one chip keeps the O14 single-device compile and execute exactly
  def call(self, name, T, **kw):
    a = T(); a.struct_size = ctypes.sizeof(T)  # noqa: E702
    for k, v in kw.items(): setattr(a, k, v)
    if err:=FN(getattr(self.api, name))(ctypes.byref(a)):
      m = P.PJRT_Error_Message_Args(); m.struct_size = ctypes.sizeof(m); m.error = err; FN(self.api.PJRT_Error_Message)(ctypes.byref(m))  # noqa: E702
      msg = ctypes.string_at(m.message, m.message_size).decode(errors='replace')
      d = P.PJRT_Error_Destroy_Args(); d.struct_size = ctypes.sizeof(d); d.error = err; FN(self.api.PJRT_Error_Destroy)(ctypes.byref(d))  # noqa: E702
      raise RuntimeError(f"{name}: {msg}")
    return a
  def wait(self, ev):
    if ev:
      try: self.call("PJRT_Event_Await", P.PJRT_Event_Await_Args, event=ev)
      finally: self.call("PJRT_Event_Destroy", P.PJRT_Event_Destroy_Args, event=ev)
  def h2d(self, raw:bytes, ty:str, shape:tuple, dev):  # upload straight into the shape (and so the tiled layout) the kernel takes
    buf, dims = (ctypes.c_char * len(raw)).from_buffer_copy(raw), (ctypes.c_int64 * len(shape))(*shape)
    a = self.call("PJRT_Client_BufferFromHostBuffer", P.PJRT_Client_BufferFromHostBuffer_Args, client=self.client, data=ctypes.addressof(buf),
                  type=PT[ty], dims=ctypes.addressof(dims), num_dims=len(shape), device=dev,
                  host_buffer_semantics=P.PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes)
    self.wait(a.done_with_host_buffer); return a.buffer  # noqa: E702
  def d2h(self, h, nbytes:int, rank:int) -> bytes:  # the device layout is tiled: ask for dense row-major
    out, m2m, lay = (ctypes.c_char * nbytes)(), (ctypes.c_int64 * rank)(*range(rank-1, -1, -1)), MemLayout()
    lay.struct_size, lay.tiled.struct_size, lay.type = ctypes.sizeof(MemLayout), ctypes.sizeof(MLT), 0
    lay.tiled.m2m, lay.tiled.m2m_n = ctypes.addressof(m2m), rank
    self.wait(self.call("PJRT_Buffer_ToHostBuffer", P.PJRT_Buffer_ToHostBuffer_Args, src=h, host_layout=ctypes.addressof(lay),
                        dst=ctypes.addressof(out), dst_size=nbytes).event)
    return bytes(out)
  def free(self, h): self.call("PJRT_Buffer_Destroy", P.PJRT_Buffer_Destroy_Args, buffer=h)
  def copy(self, h, dev): return self.call("PJRT_Buffer_CopyToDevice", P.PJRT_Buffer_CopyToDevice_Args, buffer=h, dst_device=dev).dst_buffer
  def compile(self, text:str):
    code, fmt, opts = text.encode(), b"mlir", PORTABLE if self.portable else OPTS; ob = ctypes.create_string_buffer(opts, len(opts))  # noqa: E702
    prog = P.PJRT_Program(); prog.struct_size = ctypes.sizeof(prog)  # noqa: E702
    cb, fb = ctypes.create_string_buffer(code, len(code)), ctypes.create_string_buffer(fmt)
    prog.code, prog.code_size, prog.format, prog.format_size = ctypes.addressof(cb), len(code), ctypes.addressof(fb), len(fmt)
    return self.call("PJRT_Client_Compile", P.PJRT_Client_Compile_Args, client=self.client, program=ctypes.addressof(prog),
                     compile_options=ctypes.addressof(ob), compile_options_size=len(opts)).executable
  def execute(self, exe, args:list, nout:int, dev):
    argv = (ctypes.c_void_p * len(args))(*args); argl = (ctypes.c_void_p * 1)(ctypes.addressof(argv))  # noqa: E702
    outs, ev = (ctypes.c_void_p * nout)(), (ctypes.c_void_p * 1)(); outl = (ctypes.c_void_p * 1)(ctypes.addressof(outs))  # noqa: E702
    eo = P.PJRT_ExecuteOptions(); eo.struct_size = ctypes.sizeof(eo)  # noqa: E702
    self.call("PJRT_LoadedExecutable_Execute", P.PJRT_LoadedExecutable_Execute_Args, executable=exe, options=ctypes.addressof(eo),
              argument_lists=ctypes.addressof(argl), num_devices=1, num_args=len(args), output_lists=ctypes.addressof(outl),
              device_complete_events=ctypes.addressof(ev), execute_device=dev if self.portable else None)
    return list(outs), ev[0]

@functools.cache
def client() -> PJRT: return PJRT()  # libtpu allows one client per process: every TPU:n shares it

class TPUBuf:  # raw host bytes until a kernel says what dtype and shape they are, then a PJRT device buffer (outputs stay on device until read)
  h:Any; ty:str|None; dims:Any  # noqa: E702
  def __init__(self, nbytes:int): self.nbytes, self.raw, self.h, self.ty, self.dims = nbytes, bytearray(nbytes), None, None, None

class TPUView(NamedTuple): base:TPUBuf; offset:int; nbytes:int  # noqa: E702

class TPUAllocator(Allocator['TPUDevice']):
  lru = False
  def _alloc(self, size:int, options:BufferSpec): return BufferStorage(TPUBuf(size))
  def _free(self, storage:BufferStorage, options:BufferSpec): self.dev.drop(storage.buf)
  def _copyin(self, dest:TPUBuf, src:memoryview):
    if isinstance(dest, TPUView): raise NotImplementedError("partial TPU writes")
    self.dev.drop(dest); dest.raw = bytearray(src.cast('B'))  # noqa: E702
  def _copyout(self, dest:memoryview, src:TPUBuf|TPUView):
    self.dev.synchronize(); base, off, size = src if isinstance(src, TPUView) else (src, 0, src.nbytes)  # noqa: E702
    dest[:] = (self.dev.pjrt.d2h(base.h, base.nbytes, len(base.dims)) if base.h is not None else base.raw)[off:off+size]
  def _offset(self, buf:TPUBuf, size:int, offset:int):
    if offset < 0 or size < 0 or offset+size > buf.nbytes: raise ValueError("out-of-bounds TPU view")
    return buf if not offset and size == buf.nbytes else TPUView(buf, offset, size)
  def _transfer(self, dest:TPUBuf, src:TPUBuf|TPUView, src_dev:TPUDevice):  # chip to chip through PJRT; host bytes and views go via the host
    if isinstance(dest, TPUView): raise NotImplementedError("partial TPU writes")
    if isinstance(src, TPUView) or src.h is None:
      mv = memoryview(bytearray(src.nbytes)); src_dev.allocator._copyout(mv, src); return self._copyin(dest, mv)  # noqa: E702
    self.dev.drop(dest); dest.h, dest.ty, dest.dims, dest.raw = self.dev.pjrt.copy(src.h, self.dev.chip), src.ty, src.dims, bytearray()  # noqa: E702

class TPUProgram(Program['TPUDevice']):
  def __init__(self, dev:TPUDevice, obj, links):
    self.dev, self.name, self.profile_key = dev, obj.name, obj.profile_key; text = obj.lib.decode(); hdr = text.split('\n', 1)[0][3:].split()  # noqa: E702
    self.sig, self.exe = [(io, ty, int(n), tuple(map(int, d.split('x')))) for _, io, ty, n, d in (x.split(':') for x in hdr)], dev.pjrt.compile(text)
    weakref.finalize(self, dev.pjrt.call, "PJRT_LoadedExecutable_Destroy", P.PJRT_LoadedExecutable_Destroy_Args, executable=self.exe)
  def __call__(self, *bufs, global_size=(1, 1, 1), local_size=(1, 1, 1), wait=False, timeout=None):
    pj, ins, outs, temps = self.dev.pjrt, [], [], []
    try:
      for b, (io, ty, n, dims) in zip(bufs, self.sig, strict=True):
        if b.nbytes != n*SZ[ty]: raise ValueError("TPU buffer size mismatch")
        if io == 'o':
          if isinstance(b, TPUView): raise NotImplementedError("partial TPU writes")
          outs.append((b, ty, dims))
        elif isinstance(b, TPUView): temps.append(self.dev.read_view(b, ty, dims)); ins.append(temps[-1])  # noqa: E702
        else: ins.append(self.dev.shaped(b, ty, dims))
      st = time.perf_counter(); hs, ev = pj.execute(self.exe, ins, len(outs), self.dev.chip); self.dev.pending.append(ev)  # noqa: E702
    finally:
      for h in temps: pj.free(h)
    for (b, ty, dims), h in zip(outs, hs): self.dev.drop(b); b.h, b.ty, b.dims, b.raw = h, ty, dims, None  # noqa: E702
    if wait: self.dev.synchronize(); return time.perf_counter() - st  # noqa: E702

class TPUDevice(Compiled):
  renderers = [StableHLORenderer]
  pending:list; helpers:dict  # noqa: E702
  def __init__(self, device:str):
    self.pjrt, self.pending, self.helpers = client(), [], {}; NO_MEMORY_PLANNER.value = 1  # noqa: E702
    self.chip = self.pjrt.devs[int(device.partition(':')[2] or 0)]
    super().__init__(device, TPUAllocator(self), TPUProgram, arch="v6e")
  def helper(self, h, ty:str, src:tuple, dst:tuple, sl:tuple|None=None):  # cached on-device reshape (and slice) executable
    T, n = lambda d: f"tensor<{'x'.join(map(str, d))}x{ty}>", math.prod(src); i, j = sl or (0, n); f = (j-i,)  # noqa: E702
    if (key:=(ty, src, dst, sl)) not in self.helpers:
      self.helpers[key] = self.pjrt.compile(f"""module @h {{ func.func public @main(%x: {T(src)}) -> {T(dst)} {{
      %f = stablehlo.reshape %x : ({T(src)}) -> {T((n,))}
      %s = stablehlo.slice %f [{i}:{j}] : ({T((n,))}) -> {T(f)}
      %v = stablehlo.reshape %s : ({T(f)}) -> {T(dst)}
      return %v : {T(dst)} }} }}""")
    (out,), ev = self.pjrt.execute(self.helpers[key], [h], 1, self.chip); self.pending.append(ev); return out  # noqa: E702
  def shaped(self, b:TPUBuf, ty:str, dims:tuple):
    if b.h is None: b.h, b.ty, b.dims = self.pjrt.h2d(bytes(b.raw), ty, dims, self.chip), ty, dims
    if b.ty != ty: raise NotImplementedError("TPU reinterpret requires an explicit bitcast")
    if b.dims != dims: h = self.helper(b.h, ty, b.dims, dims); self.pjrt.free(b.h); b.h, b.dims = h, dims  # adopt the new shape: no copy kept  # noqa: E702
    return b.h
  def read_view(self, v:TPUView, ty:str, dims:tuple):
    # A view is a live alias. Slice the current handle on device instead of snapshotting through the host.
    b, off, size = v
    if b.h is None: return self.pjrt.h2d(bytes(b.raw[off:off+size]), ty, dims, self.chip)
    if b.ty != ty or off%SZ[ty]: raise NotImplementedError("unaligned or reinterpreted TPU view")
    return self.helper(b.h, ty, b.dims, dims, (off//SZ[ty], (off+size)//SZ[ty]))
  def drop(self, b:TPUBuf):
    if b.h is not None: self.pjrt.free(b.h)
    b.h = b.ty = b.dims = None
  def synchronize(self, timeout=None):
    events, self.pending, errs = self.pending, [], []
    for ev in events:
      try: self.pjrt.wait(ev)
      except RuntimeError as err: errs.append(err)
    if errs: raise errs[0]
