import unittest
from tinygrad import Tensor, dtypes
from tinygrad.helpers import Context, getenv
from tinygrad.uop.ops import UOp
import test.null.test_hcq2 as h
from test.null.test_hcq2 import scheduled, queues, calls, run, rotations, devices_of, T, chain

# Multi-device batches: copy -> allreduce -> compute over GPUS=2 and 4 devices. Every queue rotation must drain (no deadlock),
# every device bumps its timeline exactly once and only after its own calls, and nothing runs before the previous batch is done.
GPUS = [int(x) for x in str(getenv("GPUS", "2,4")).split(",")]
def devs(n:int) -> tuple[str, ...]: return tuple("NULL" if i == 0 else f"NULL:{i}" for i in range(n))

class TestHCQ2MultiDevice(unittest.TestCase):
  def setUp(self): self.enterContext(Context(DEV="NULL"))

  def check(self, batch:UOp) -> UOp:
    cs = calls(batch)
    for prio in rotations(batch) + [r[::-1] for r in rotations(batch)]:
      log, left, timelines = run(batch, prio=prio)
      self.assertFalse(any(left.values()), f"deadlock, left {left}")
      for d in batch.arg.hcq.device:
        bumps = [i for i, x in enumerate(log) if x == d]
        self.assertEqual((len(bumps), timelines[d]), (1, T + 1), f"{d} must bump its timeline once")
        self.assertTrue(all(i < bumps[0] for i, x in enumerate(log) if isinstance(x, int) and d in devices_of(cs[x])), f"{d} bumps too early")
    for d in batch.arg.hcq.device:
      log = run(batch, done={d: T - 1})[0]
      self.assertFalse([x for x in log if isinstance(x, int) and d in devices_of(cs[x])], f"{d} runs before its previous batch is done")
    return batch

  def batches(self, *ts:Tensor) -> list[UOp]: return [self.check(b) for b in scheduled(*ts)]

  def copy_allreduce_compute(self, n:int, pre:int, post:int) -> Tensor:
    x = chain(Tensor.ones(8 * n, dtype=dtypes.int32).contiguous().realize(), pre)  # long or short producer on device 0
    s = x.shard(devs(n), axis=0)                                                    # copies to every peer
    r = (s.reshape(n, 8) * 2).sum(0)                                                # sum over the sharded axis: an allreduce
    return chain(r.contiguous(), post)                                              # compute after the allreduce on every lane

  def test_copy_allreduce_compute(self):
    for n in GPUS:
      bs = self.batches(self.copy_allreduce_compute(n, 3, 3))
      self.assertGreaterEqual(len({d for b in bs for d in b.arg.hcq.device}), n)
      self.assertTrue(any(name.startswith("COPY") for b in bs for _, name in queues(b)))

  def test_reversed_lengths_and_ties(self):
    for n in GPUS:
      for pre, post in [(1, 40), (40, 1), (16, 16), (0, 0)]:
        with self.subTest(n=n, pre=pre, post=post): self.batches(self.copy_allreduce_compute(n, pre, post))

  def test_ring_of_peer_copies(self):
    # each device consumes its predecessor's result: a chain of cross-device waits in both directions
    for n in GPUS:
      for order in (list(range(n)), list(range(n))[::-1]):
        x = Tensor.ones(4, dtype=dtypes.int32, device=devs(n)[order[0]]).contiguous().realize()
        for i in order[1:]: x = chain(x.to(devs(n)[i]), 2)
        self.batches(x)

  def test_more_than_1050_ops(self):
    n = max(GPUS)
    y = chain(chain(Tensor.ones(4, dtype=dtypes.int32).contiguous().realize(), 1060).to(devs(n)[-1]), 1060)
    bs = self.batches(y)
    self.assertGreater(sum(len(calls(b)) for b in bs), 2100)

class TestHCQ2MultiProgress(unittest.TestCase):
  replay = h.TestBoundedProgress.replay  # reuse the stalled-stream replay without collecting its tests twice
  # synthetic submit plans across 4 device queues, reversed lengths and ties at >1,050 commands, under a 2-deep stalled stream
  qs = [(f"NULL:{i}" if i else "NULL", name) for i in range(4) for name in ("COMPUTE:0", "COPY:0")]

  def test_fan_in_allreduce_long(self):
    for lengths in ([1100, 1080, 1060, 1051], [1051, 1060, 1080, 1100], [1100] * 4):
      ls = {q: n for q, n in zip(self.qs[::2], lengths)}
      # every lane waits at its midpoint for every other lane's midpoint, then finishes: a staged allreduce
      signals = {i: (q, ls[q] // 2 - 1) for i, q in enumerate(ls)}
      waits = {q: [(ls[q] // 2, t) for t, p in enumerate(ls) if p != q] for q in ls}
      order = self.replay(ls, waits, signals)
      self.assertEqual(sorted(set(order)), sorted(ls))

  def test_copy_then_compute_reversed(self):
    for copy_len, compute_len in [(1060, 4), (4, 1060), (1100, 1100)]:
      ls = {self.qs[1]: copy_len, self.qs[2]: compute_len, self.qs[4]: compute_len}
      signals = {1: (self.qs[1], copy_len - 1)}
      order = self.replay(ls, {self.qs[2]: [(0, 1)], self.qs[4]: [(0, 1)]}, signals)
      self.assertEqual(order[0], self.qs[1])

if __name__ == "__main__":
  unittest.main()
