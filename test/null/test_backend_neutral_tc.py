import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tinygrad import Tensor, dtypes
from tinygrad.codegen import to_program
from tinygrad.renderer import Compiler, Target
from tinygrad.renderer.cstyle import HIPRenderer, MetalRenderer
from tinygrad.renderer.llvmir import AMDLLVMRenderer
from tinygrad.renderer.ptx import PTXRenderer
from tinygrad.uop.ops import Ops

# comgr and MTLCompiler are only needed to run kernels, lowering and rendering tensor cores works without them
def hip(arch:str) -> HIPRenderer:
  with patch("tinygrad.runtime.support.compiler_amd.HIPCompiler", lambda _: Compiler()): return HIPRenderer(Target("AMD", arch=arch))
def metal() -> MetalRenderer:
  with patch.dict("sys.modules", {"tinygrad.runtime.ops_metal": SimpleNamespace(MetalCompiler=Compiler)}):
    return MetalRenderer(Target("METAL", arch="Apple9"))

# renderer -> the matrix-accumulate instruction it emits for a tensor core
RENDERERS = {"AMDLLVM:gfx1100": (lambda: AMDLLVMRenderer(Target("AMD", arch="gfx1100")), "llvm.amdgcn.wmma."),
             "AMDLLVM:gfx942": (lambda: AMDLLVMRenderer(Target("AMD", arch="gfx942")), "llvm.amdgcn.mfma."),
             "HIP:gfx1100": (lambda: hip("gfx1100"), "__builtin_amdgcn_wmma_"), "HIP:gfx942": (lambda: hip("gfx942"), "__builtin_amdgcn_mfma_"),
             "METAL": (metal, "simdgroup_multiply_accumulate"), "PTX:sm_80": (lambda: PTXRenderer(Target("CUDA", arch="sm_80")), "mma.sync.aligned.")}

def matmul(dt=dtypes.half) -> Tensor: return Tensor.empty(64, 64, dtype=dt) @ Tensor.empty(64, 64, dtype=dt)
def gqa(pv:bool, H=4, KV=2, S=32, D=32) -> Tensor:
  # grouped-query attention, each kv head is shared by H//KV query heads
  x, kv = Tensor.empty(1, H, S, S if pv else D, dtype=dtypes.half), Tensor.empty(1, KV, 1, S, D, dtype=dtypes.half)
  kv = kv.expand(1, KV, H//KV, S, D).reshape(1, H, S, D)
  return x @ (kv if pv else kv.transpose(-1, -2))

class TestBackendNeutralTensorCores(unittest.TestCase):
  def check(self, ren:str, out:Tensor, inst:str|None=None):
    make, default_inst = RENDERERS[ren]
    prg = to_program(out.schedule_linear().src[-1].src[0], make())
    self.assertTrue(any(u.op is Ops.WMMA for u in prg.src[1].src), f"{ren} didn't use tensor cores")
    self.assertIn(inst or default_inst, prg.src[2].arg)
  def check_all(self, f):
    for ren in RENDERERS:
      with self.subTest(ren): self.check(ren, f())

  def test_matmul(self): self.check_all(matmul)
  # the query head and sequence ranges merge, k and v only read the merged range divided by S*H//KV: constant on every tensor core tile
  def test_gqa_qk(self): self.check_all(lambda: gqa(pv=False))
  def test_gqa_pv(self): self.check_all(lambda: gqa(pv=True))

  def test_gfx942_int8(self):
    self.check("AMDLLVM:gfx942", matmul(dtypes.int8), "llvm.amdgcn.mfma.i32.16x16x32.i8")
    self.check("HIP:gfx942", matmul(dtypes.int8), "__builtin_amdgcn_mfma_i32_16x16x32_i8")

if __name__ == "__main__":
  unittest.main()
