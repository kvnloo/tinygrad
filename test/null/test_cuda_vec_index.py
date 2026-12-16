import re, shutil, subprocess, tempfile, unittest
from unittest import mock
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import Ops
from tinygrad.codegen import to_program
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.helpers import Target, Context

LANES = "xyzwabcdefghijkl"

def cuda_renderer() -> CUDARenderer:
  # render only, nvrtc is not needed to produce the source
  with mock.patch("tinygrad.runtime.support.compiler_cuda.NVRTCCompiler", **{"return_value.compile_cached.return_value": b""}):
    return CUDARenderer(Target("CUDA", arch="sm_80"))

def render_q8_matvec(N=256, K=1024) -> str:
  # GGUF_Q8_ALIGNED weights (half scales times int8 values); W3A reads the int8 values 16 lanes at a time
  scales, values = Tensor.empty(N*K//32, 1, dtype=dtypes.half), Tensor.empty(N*K//32, 32, dtype=dtypes.int8)
  out = Tensor.empty(1, K, dtype=dtypes.half).linear((scales.float()*values).reshape(N, K).T)
  with Context(W3A=1, GGUF_Q8_SCHEDULE=1): prg = to_program(out.schedule_linear().src[-1].src[0], cuda_renderer())
  return next(s.arg for s in prg.src if s.op is Ops.SOURCE)

def run_on_host(struct:str, vec:str) -> int:
  # builds the rendered struct as host C++ and returns the first lane that operator[] reads wrong, or -1
  main = f"int main() {{ {vec} v = {{{', '.join(str(100+k) for k in range(16))}}};" \
         " for (int k = 0; k < 16; k++) if (v[k] != 100+k) return 1+k; return 0; }"
  with tempfile.TemporaryDirectory() as d:
    src = f"#define __device__\n#define __align__(n) alignas(n)\n{struct}\n{main}\n"
    subprocess.run(["clang++", "-std=c++17", "-w", "-x", "c++", "-", "-o", f"{d}/a"], input=src.encode(), check=True)
    return subprocess.run([f"{d}/a"]).returncode - 1

class TestCUDAVecIndex(unittest.TestCase):
  def check_struct(self, struct:str, vec:str):
    self.assertIn("operator[]", struct)
    self.assertNotIn(re.search(r"operator\[\]\(int (\w+)\)", struct).group(1), LANES)
    for k, lane in enumerate(LANES): self.assertIn(f"case {k}: return {lane};", struct)
    if shutil.which("clang++"): self.assertEqual(run_on_host(struct, vec), -1)

  def test_q8_matvec_int8_lanes(self):
    src = render_q8_matvec()
    self.assertIn("[12]", src)
    self.check_struct(next(l for l in src.splitlines() if l.startswith("struct __align__(16) signed_char16 ")), "signed_char16")

  def test_uint8_lanes(self):
    self.check_struct(cuda_renderer().render_vector_prefix(dtypes.uint8, 16), "unsigned_char16")

if __name__ == "__main__":
  unittest.main()
