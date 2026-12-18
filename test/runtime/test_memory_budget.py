import time, unittest
import numpy as np
from tinygrad import Tensor
from tinygrad.uop.ops import Ops
from tinygrad.helpers import Context

# fwd+bwd of a deep MLP: every layer activation is saved for the backward pass. MEMORY_BUDGET (bytes of materialised intermediates)
# makes the scheduler recompute activations instead of storing them, with no model code.
H, BATCH = 64, 32

def mlp(layers:int, seed=0):
  Tensor.manual_seed(seed)
  ws = [(Tensor.randn(H, H) * 0.1).realize() for _ in range(layers)]
  for w in ws: w.requires_grad = True
  h = Tensor.randn(BATCH, H).realize()
  for w in ws: h = (h @ w).relu()
  return ws, h.sum()

def stored_bytes(ts:list[Tensor]) -> int:
  # bytes of every distinct intermediate buffer the schedule allocates
  linear, _ = Tensor.linear_with_externs(*ts)
  allocs = {a.storage_base for c in linear.src if c.src[0].op is Ops.SINK for a in c.src[1:] if a.storage_base.op is Ops.ALLOC}
  return sum(a.max_numel() * a.dtype.itemsize for a in allocs)

def grads(layers:int, **ctx):
  with Context(CACHELEVEL=0, SCACHE=0, **ctx):
    ws, loss = mlp(layers)
    gs = loss.gradient(*ws)
    return [g.numpy() for g in gs]

def sched_bytes(layers:int, **ctx) -> int:
  with Context(CACHELEVEL=0, SCACHE=0, **ctx):
    ws, loss = mlp(layers)
    return stored_bytes(loss.gradient(*ws))

class TestMemoryBudget(unittest.TestCase):
  def test_budget_reduces_peak_bytes(self):
    base = sched_bytes(6)
    self.assertGreater(base, 0)
    got = sched_bytes(6, MEMORY_BUDGET=base // 2)
    self.assertLessEqual(got, base * 0.9, f"budget {base//2}: {got} vs unbudgeted {base}")

  def test_parity_with_unbudgeted(self):
    ref = grads(6)
    got = grads(6, MEMORY_BUDGET=sched_bytes(6) // 2)
    for r, g in zip(ref, got): np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-5)

  def test_large_budget_is_noop(self):
    base = sched_bytes(6)
    self.assertEqual(sched_bytes(6, MEMORY_BUDGET=base * 4), base)

  def test_off_by_default(self):
    self.assertEqual(sched_bytes(6, MEMORY_BUDGET=0), sched_bytes(6))

  def test_deep_net_compiles_in_bounded_time(self):
    # recompute must not nest: removing every activation makes each backward reduce re-run the whole forward chain
    st = time.perf_counter()
    sched_bytes(12, MEMORY_BUDGET=1)
    self.assertLess(time.perf_counter() - st, 60)

  def test_unreachable_budget_still_correct(self):
    ref = grads(4)
    got = grads(4, MEMORY_BUDGET=1)
    for r, g in zip(ref, got): np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-5)

if __name__ == "__main__": unittest.main()
