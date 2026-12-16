from unittest.mock import patch
from tinygrad import Tensor, UOp
from tinygrad.engine import jit

def test_input_equivalence():
  a, b = Tensor(list(range(12))).realize(), Tensor(list(range(6))).realize()
  x, y = UOp.variable("n", 1, 12), UOp.variable("n", 1, 10)
  sh = a.shard(("CPU", "CPU:1"), 0).realize()
  def run(args, kw, fast):
    with patch.object(jit, "getenv", return_value=fast):
      try: return jit._prepare_jit_inputs(args, kw)
      except Exception as e: return type(e), str(e)
  cases = [((a,), {}), ((a.reshape(3,4),), {"z":b}), (([a, [b]], {"x":b}), {}), ((a,a), {}), ((a[1:6],), {}),
           ((x.bind(1), y.bind(3), x.bind(4)), {"a":a}), ((a,x), {}), ((sh,), {}), ((a[:x.bind(5)],), {}),
           ((a.reshape(2,6),), {"b":b,"p":x.bind(2)}), ((a,), {"z":b, "a":x.bind(3)})]
  for args, kw in cases*2: assert run(args, kw, 0) == run(args, kw, 1)
