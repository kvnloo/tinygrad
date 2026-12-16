import unittest
from tinygrad import Tensor
from tinygrad.uop.ops import Ops, UOp
from tinygrad.helpers import Target
from tinygrad.codegen import to_program
from tinygrad.renderer.stablehlo import StableHLORenderer, lower

def kernel_ast(out:Tensor) -> UOp:
  return [k.src[0] for k in out.schedule_linear().src if k.src and k.src[0].op is Ops.SINK][-1]

# StableHLO lowering is pure text, it runs without libtpu
class TestStableHLO(unittest.TestCase):
  def test_matmul_relu(self):
    a, b = Tensor.empty(64, 32), Tensor.empty(32, 16)
    txt = lower(kernel_ast((a@b).relu()))
    self.assertIn("func.func public @main(%p1: tensor<64x32xf32>, %p2: tensor<32x16xf32>) -> (tensor<64x16xf32>)", txt)
    self.assertIn('"stablehlo.dot_general"', txt)
    self.assertIn("precision HIGHEST", txt)
    self.assertIn('"stablehlo.maximum"', txt)
    self.assertIn("return %", txt)

  def test_elementwise_add(self):
    a, b = Tensor.empty(8, 4), Tensor.empty(8, 4)
    txt = lower(kernel_ast(a+b))
    self.assertIn('"stablehlo.add"', txt)
    self.assertNotIn("dot_general", txt)

  def test_reduce_sum(self):
    txt = lower(kernel_ast(Tensor.empty(16, 8).sum(axis=1)))
    self.assertIn("stablehlo.reduce", txt)
    self.assertIn("tensor<16xf32>", txt)

  def test_renderer_is_tensor_level(self):
    ren = StableHLORenderer(Target("TPU"))
    self.assertTrue(ren.tensor_level)
    ast = kernel_ast((Tensor.empty(64, 32)@Tensor.empty(32, 16)).relu())
    srcs = {s.op:s.arg for s in to_program(ast, ren).src}
    self.assertEqual(srcs[Ops.SOURCE], lower(ast))

if __name__ == '__main__':
  unittest.main()
