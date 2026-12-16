import numpy as np
import pytest
from tinygrad import Tensor, TinyJit, UOp
from tinygrad.engine.jit import JitError

def test_alias_mutation():
  state = Tensor.zeros(1, 8).contiguous().realize()
  @TinyJit
  def step(x, sp):
    state.assign(state + x + sp).realize()
    return (x + state).realize()
  x = Tensor([[float(j+1) for j in range(8)]]).realize()
  rot = [Tensor([[float(k+1)]*8]).realize() for k in range(4)]
  expected = np.zeros((1, 8))
  for i in [*range(8), *range(20, 32)]:
    if i >= 20: x = rot[i%4]
    before = x.numpy().copy()
    x = step(x, UOp.variable("sp", 0, 100).bind(i))
    expected += before+i
    np.testing.assert_equal(x.numpy(), before+expected)
  with pytest.raises(JitError, match="duplicate"): TinyJit(lambda a,b: (a+b).realize())(x,x)
  big = Tensor.arange(16).float().realize()
  twice = TinyJit(lambda a: (a*2).realize())
  with pytest.raises(JitError, match="real buffers"): twice(big[1:5])
  for i in range(4):
    view = big[i:i+4].clone().realize().reshape(2,2)
    np.testing.assert_equal(twice(view).numpy(), np.arange(i,i+4).reshape(2,2)*2)
  twice.captured.free_intermediates()
  np.testing.assert_equal(twice(view).numpy(), view.numpy()*2)
  twice.reset()
  np.testing.assert_equal(twice(view).numpy(), view.numpy()*2)
