import pickle
from unittest.mock import Mock, patch
from types import SimpleNamespace
from tinygrad import Tensor, TinyJit, UOp, Context, dtypes
from tinygrad.device import Buffer
from tinygrad.engine import realize as r
from tinygrad.dtype import AddrSpace
import pytest

def test_rebind():
  plans, seen = {}, []
  ctx = r.ExecContext(jit=True, plans=plans)
  call, ast = Mock(), Mock()
  ast.arg.globals = (0,)
  ast.arg.launch_dims.return_value = ((1,1,1), (1,1,1))
  ast.kernel_params = [SimpleNamespace(arg=SimpleNamespace(slot=0), addrspace=AddrSpace.GLOBAL)]
  call.src = (None, Mock())
  def rt(x, **kw): seen.append(x)
  base = Buffer("CPU", 64).ensure_allocated()
  view = base.view(8, 8)
  with Context(JIT_EXEC_PLAN=1), patch.object(r, "_buffer", return_value=view) as buf, patch.object(r, "get_runtime", return_value=rt), \
       patch.dict(r.runtime_cache, {(ast.key,"CPU"):rt, (ast.key,"CPU:1"):rt}):
    def launch(device="CPU"): r.exec_kernel(ctx,call,ast,device)
    launch()
    view.deallocate()
    base.deallocate()
    launch()
    assert view.is_allocated() and seen[-1] == view.get_buf("CPU")
    buf.return_value = base.view(16, 16)
    launch()
    assert seen[-1] == buf.return_value.get_buf("CPU")
    handles = [bytearray(1) for _ in range(4)]
    with patch.object(buf.return_value, "get_buf", side_effect=handles) as mapped:
      for device in ("CPU","CPU","CPU:1","CPU:1"): launch(device)
      assert all(x is y for x,y in zip(seen[-4:],handles)) and mapped.call_args.args == ("CPU:1",)
    with patch.object(buf.return_value, "get_buf", side_effect=KeyError("sp")), pytest.raises(RuntimeError, match="unbound Variable"): launch()
    r.runtime_cache.clear()
    n = ast.arg.launch_dims.call_count
    launch()
    assert ast.arg.launch_dims.call_count == n+1
    with patch.object(r, "PROFILE", True): launch()
    assert not plans

def test_capture_and_dag():
  a = UOp.const(1)
  for _ in range(1500): a = a+a
  assert not r._has_param(a) and r._has_param(a+UOp.param(0,dtypes.int,1))
  with Context(JIT_EXEC_PLAN=1):
    f = TinyJit(lambda x: (x+1).realize())
    for i in range(5): assert f(Tensor([i])).item() == i+1
    g = pickle.loads(pickle.dumps(f))
    assert not g.captured._plans and g(Tensor([4])).item() == 5
    f.captured.free_intermediates()
    assert not f.captured._plans and f(Tensor([5])).item() == 6
