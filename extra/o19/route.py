"""O19b: route a CUDA submit's calls through the o19.c driver shim (build: cc -O2 -shared -fPIC o19.c -lcuda -o libo19.so, run with
O19_LIB=path/to/libo19.so). Each run of contiguous cuLaunchKernel calls is one graph segment (slot) the shim captures on first replay
and relaunches with cuGraphLaunch afterwards; copies go through the shim so it can order them against open segments."""
import ctypes
from typing import Any
from tinygrad.helpers import getenv
from tinygrad.runtime.autogen import cuda
from tinygrad.runtime.ops_cuda import check
from tinygrad.runtime.support.c import DLL

MAX_SEGMENTS = 16  # graph slots in o19.c

def driver19() -> Any:
  if "o19" not in DLL._loaded_:
    lib = DLL._loaded_["o19"] = ctypes.CDLL(getenv("O19_LIB", ""))
    check(lib.init19())
  return DLL._loaded_["o19"]

def route19(ops:list[tuple], device:str) -> list[tuple]:
  kernels = [i for i, op in enumerate(ops) if op[0] is cuda.cuLaunchKernel]
  runs: list[list[int]] = []
  for idx in kernels:
    if not runs or runs[-1][-1]+1 != idx: runs.append([])
    runs[-1].append(idx)
  # (index in its segment, segment length + (slot << 16)); (0, 0) launches directly (a multi-GPU device or too many segments)
  segments = {i:(i-run[0], len(run)+(slot<<16)) for slot, run in enumerate(runs) for i in run}
  graphed = device == "CUDA" and len(runs) <= MAX_SEGMENTS
  ret = []
  for i, (fn, *args) in enumerate(ops):
    if i in segments: fn, args = driver19().submit19, [*args, *(segments[i] if graphed else (0, 0))]
    elif fn is cuda.cuMemcpyAsync: fn = driver19().copy19
    ret.append((fn, *args))
  return ret
