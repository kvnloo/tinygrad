"""CPU replay probe. Isolate each stage so the recorded program IDs come from executed runtimes."""
import json, os
from unittest.mock import patch
import numpy as np
from tinygrad import Tensor, TinyJit, Context, UOp
from tinygrad.engine import realize
from tinygrad.nn.splitkv import splitkv_partials, merge_partials

def test_launch_markers():
  original, records = realize.get_runtime, []
  def instrument(device, ast, cache=True):
    rt = original(device, ast, cache)
    def launch(*args, **kwargs):
      result = rt(*args, **kwargs)
      records.append((layer, pos, phase, ast.key.hex(), device))
      return result
    return launch

  def partial(q, k, v, sp):
    state = splitkv_partials(q, k[:,:,:sp+1], v[:,:,:sp+1], 4)
    Tensor.realize(*state)
    return tuple(state)

  def merge(m, l, u):
    state = merge_partials(m, l, u, -1)
    return (state.u / state.l.unsqueeze(-1)).reshape(1,1,1,8).realize()

  def stock(q, k, v, sp):
    return q.scaled_dot_product_attention(k[:,:,:sp+1], v[:,:,:sp+1]).realize()

  layers = int(os.getenv("PROBE_LAYERS", "2"))
  steps = int(os.getenv("PROBE_STEPS", "3"))
  for layer in range(layers):
    q, k, v = (Tensor.randn(*shape).realize() for shape in [(1,1,1,8),(1,1,1024,8),(1,1,1024,8)])
    a, b, control = TinyJit(partial), TinyJit(merge), TinyJit(stock)
    with Context(SPLITKV=0), patch.object(realize, "get_runtime", instrument):
      for pos in range(960-2,960+steps):
        sp = UOp.variable("position",0,1023).bind(pos)
        for phase, fn, args in (("partial",a,(q,k,v,sp)), ("stock",control,(q,k,v,sp))):
          start = len(records)
          ret = fn(*args)
          if phase == "partial": parts = ret
          if pos >= 960: assert len(records) > start
        phase, start = "merge", len(records)
        got = b(*parts)
        if pos >= 960: assert len(records) > start
        phase = "readback"
        np.testing.assert_allclose(got.numpy(), ret.numpy(), atol=2e-5, rtol=1e-4)
  if path:=os.getenv("PROBE_LOG"):
    with open(path,"w") as f: json.dump([r for r in records if r[1]>=960 and r[2]!="readback"],f)
