import unittest, random
import numpy as np
from tinygrad import Tensor, TinyJit
from tinygrad.llm.paged_kv import PagedKV

B, P, PAGE, N_PAGES, H, HKV, D = 4, 4, 4, 10, 4, 2, 8  # 10 pages for 4 slots x 4 pages: sharing is forced

def ref_attn(q, K, V):  # q (H,D), K/V (HKV,L,D) -> (H,D)
  out = np.zeros_like(q)
  for h in range(H):
    s = K[h // (H // HKV)] @ q[h] / np.sqrt(D)
    p = np.exp(s - s.max())
    p /= p.sum()
    out[h] = p @ V[h // (H // HKV)]
  return out

class Sim:
  """Continuous batching: seqs arrive/finish at different steps, pages come from a shared free list and are reused dirty."""
  def __init__(self, seed, dirty=True):
    self.rng, self.np = random.Random(seed), np.random.default_rng(seed)
    self.kv = PagedKV(N_PAGES, PAGE, HKV, D)
    if dirty: self.kv.pool.assign(Tensor(self.np.standard_normal(self.kv.pool.shape).astype(np.float32))).realize()
    self.free = list(range(N_PAGES))
    self.slots: list = [None] * B  # dict(pages, pos, K, V, goal)
    self.jit = TinyJit(lambda q, k, v, t, p, a: self.kv.step(q, k, v, t, p, a).realize())
    self.steps, self.max_err, self.admitted, self.evicted = 0, 0.0, 0, 0

  def tick(self, arrive:bool):
    for i in range(B):  # evict finished
      s = self.slots[i]
      if s is not None and s["pos"] == s["goal"]:
        self.free += s["pages"]
        self.slots[i] = None
        self.evicted += 1
    for i in range(B):  # admit
      if self.slots[i] is None and arrive and self.rng.random() < 0.7 and self.free:
        empty = np.zeros((HKV, 0, D), np.float32)
        self.slots[i] = dict(pages=[], pos=0, K=empty, V=empty, goal=self.rng.randint(1, P*PAGE))
        self.admitted += 1
    act = [s is not None for s in self.slots]
    if not any(act): return False
    table, pos = np.zeros((B, P), np.int32), np.zeros(B, np.int32)
    for i, s in enumerate(self.slots):
      if s is None: continue
      if s["pos"] % PAGE == 0:
        if not self.free:  # out of pages: stall this row
          act[i] = False
          continue
        s["pages"].append(self.free.pop(self.rng.randrange(len(self.free))))  # non-contiguous on purpose
      table[i, :len(s["pages"])] = s["pages"]
      pos[i] = s["pos"]
    q, k, v = (self.np.standard_normal(sh).astype(np.float32) for sh in ((B, H, 1, D), (B, HKV, 1, D), (B, HKV, 1, D)))
    out = self.jit(Tensor(q), Tensor(k), Tensor(v), Tensor(table), Tensor(pos), Tensor(np.array(act))).numpy()
    for i, s in enumerate(self.slots):
      if s is None or not act[i]: continue
      s["K"], s["V"] = np.concatenate([s["K"], k[i]], 1), np.concatenate([s["V"], v[i]], 1)
      self.max_err = max(self.max_err, float(np.abs(out[i, :, 0] - ref_attn(q[i, :, 0], s["K"], s["V"])).max()))
      s["pos"] += 1
    self.steps += 1
    return True

class TestPagedKV(unittest.TestCase):
  def test_continuous_batching_matches_contiguous_reference(self):
    for seed in range(3):
      sim = Sim(seed)
      for t in range(60): sim.tick(arrive=t < 40)
      self.assertGreater(sim.admitted, 6)  # slots churned
      self.assertGreater(sim.evicted, 3)
      self.assertGreater(sim.steps, 20)
      self.assertLess(sim.max_err, 1e-5, f"seed {seed}")
      self.assertEqual(sim.jit.cnt, sim.steps)  # one capture, every step replays the same graph
      self.assertIsNotNone(sim.jit.captured)

  def test_inactive_row_writes_nothing(self):
    kv = PagedKV(N_PAGES, PAGE, HKV, D)
    kv.pool.assign(Tensor.ones(*kv.pool.shape)).realize()
    t = Tensor(np.zeros((B, P), np.int32))
    kv.write(Tensor.full((B, HKV, 1, D), 7.), Tensor.full((B, HKV, 1, D), 7.), t, Tensor(np.zeros(B, np.int32)), Tensor(np.zeros(B, bool)))
    np.testing.assert_array_equal(kv.pool.numpy(), np.ones(kv.pool.shape, np.float32))

  def test_write_hits_only_its_cell(self):
    kv = PagedKV(N_PAGES, PAGE, HKV, D)
    table = np.array([[5, 2, 0, 0], [7, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], np.int32)
    pos = np.array([PAGE + 1, 2, 0, 0], np.int32)  # row0 -> page 2 offset 1, row1 -> page 7 offset 2
    active = Tensor(np.array([1, 1, 0, 0], bool))
    kv.write(Tensor.full((B, HKV, 1, D), 3.), Tensor.full((B, HKV, 1, D), 4.), Tensor(table), Tensor(pos), active)
    pool = kv.pool.numpy()
    exp = np.zeros_like(pool)
    exp[0, 2, :, 1], exp[1, 2, :, 1], exp[0, 7, :, 2], exp[1, 7, :, 2] = 3., 4., 3., 4.
    np.testing.assert_array_equal(pool, exp)

if __name__ == "__main__": unittest.main()
