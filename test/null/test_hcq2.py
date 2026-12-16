import unittest
from collections import defaultdict
from unittest.mock import patch
from tinygrad import Device, Tensor, TinyJit, Variable, dtypes
from tinygrad.device import Compiled, ProfileGraphEvent, host_of
from tinygrad.helpers import Context, unwrap, to_tuple
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo, ParamArg
from tinygrad.uop.uir import render_uir, parse_uir
from tinygrad.engine.realize import run_linear, link_linear
from tinygrad.codegen.compile import compile_linear, lower_and_compile
import tinygrad.codegen.hcq2 as hcq2
from tinygrad.codegen.hcq2 import HCQInfo, get_call_arg_uops

def lower_hcq(*body:UOp) -> UOp: # body through lower_call, as a linear
  return UOp(Ops.LINEAR, src=(unwrap(hcq2.lower_call(UOp.sink(*body, arg=KernelInfo("test", optimized=True)).call(hcq=HCQInfo(("CPU",))))),))

def chain(x:Tensor, n:int) -> Tensor:
  for _ in range(n): x = (x + 1).contiguous()
  return x

def add_n(n:UOp, C:UOp, B:UOp) -> UOp:
  i = UOp.range(C.numel(), 0)
  return C[i].store(B[i] + n).end(i).sink(arg=KernelInfo(name="add_n"))

def chain_input(value:int=2, device="NULL") -> Tensor: return Tensor.full((4,), value, dtype=dtypes.int32, device=device).contiguous().realize()

def compiled_chain(n:int, jit=False, device="NULL") -> tuple[Tensor, UOp, list[UOp]]:
  x = chain_input(device=device)
  if jit:
    f = TinyJit(lambda a: chain(a, n).realize())
    f(x)
    return f(x), f.captured._linear, [x.uop.base, *f.captured._externs]
  linear, externs = (out:=chain(x, n)).linear_with_externs()
  return out, compile_linear(linear, cache=True), list(externs)

# NULL never runs a batch, so the scheduler is tested on the commands it hands each queue, run by a small executor with symbolic
# signals and timelines. the fence and the ffi are tested by running them on CPU, see test/runtime/test_hcq2.py.

def scheduled(*ts:Tensor, **kwargs) -> list[UOp]:
  batches, orig = list[UOp](), hcq2.sched_batches
  def track(l, profile):
    lin = orig(l, profile)
    batches.extend(c for c in lin.src if c.op is Ops.CALL and c.arg.hcq is not None)
    return lin
  with patch("tinygrad.codegen.compile.sched_batches", track): compile_linear(ts[0].linear_with_externs(*ts[1:])[0], **kwargs)
  return batches

def submits(batch:UOp) -> list[UOp]: # the submit calls of a batch sink in order
  calls, s = list[UOp](), batch.src[0]
  while s.op is Ops.AFTER: calls, s = [s.src[0]] + calls, s.src[-1]
  return calls
def queues(batch:UOp) -> dict[tuple[str, str], list[UOp]]:
  out:dict[tuple[str, str], list[UOp]] = defaultdict(list)
  for c in submits(batch.body):
    q = c.src[1]
    out[q.device, q.arg.name].extend(c.body.src)
  return out
def calls(batch:UOp) -> list[UOp]: return [c for cmds in queues(batch).values() for c in cmds if c.op is Ops.CALL]
def devices_of(call:UOp) -> set[str]: return {to_tuple(a.device)[0] for a in get_call_arg_uops(call)}

def is_slots(buf:UOp) -> bool: return (b:=buf.storage_base).op is Ops.ALLOC and b.arg.name == "slots"

def word(u:UOp) -> tuple[UOp, int]:
  if u.op is Ops.INDEX: return (v:=u.src[0].buffer_view)[0], v[1] + u.src[1].val * u.dtype.itemsize
  return u.buffer_view

T = 5 # the timeline value the last submitted batch of every device signals
def run(batch:UOp, done:dict[str, int]|None=None, prio:list|None=None) -> tuple[list, dict, dict]:
  qs, cs, mem = queues(batch), calls(batch), defaultdict(int)
  for d in batch.arg.hcq.device:
    mem[word(hcq2.timeline(d))] = (done or {}).get(d, T)
    mem[word(hcq2.timeline(d).index(1))] = T
  def val(u:UOp) -> int:
    if u.op is Ops.CONST: return u.val
    if u.op is Ops.LOAD: return mem[word(u.src[0])]
    return sum(val(s) for s in u.src)
  log:list[int|str] = [] # the calls that ran, and a device each time its timeline bumps
  while True:
    for q in (list(qs) if prio is None else prio):
      if not (cmds:=qs[q]): continue
      c = cmds[0]
      if c.op is Ops.BACKEDGE:
        if mem[word(c.src[0].src[0])] < val(c.src[2].src[1]): continue
      elif c.op is Ops.STORE:
        mem[w:=word(c.src[0])] = val(c.src[1])
        if w[0].arg.name == "timeline": log.append(w[0].device)
      elif c in cs: log.append(cs.index(c))
      cmds.pop(0)
      break
    else: return log, {q: len(cmds) for q, cmds in qs.items()}, {d: mem[word(hcq2.timeline(d))] for d in batch.arg.hcq.device}

def rotations(batch:UOp) -> list[list]: return [(qs:=list(queues(batch)))[i:] + qs[:i] for i in range(len(queues(batch)))]
def orders(batch:UOp) -> set[tuple[int, ...]]: return {tuple(x for x in run(batch, prio=p)[0] if isinstance(x, int)) for p in rotations(batch)}

class TestHCQ2Deps(unittest.TestCase):
  def test_dependencies_through_selected_slices(self):
    b = UOp.param(0, dtypes.float32, 64, device=("NULL", "NULL:1"))
    for view in [b.mselect(0).shrink(((8, 16),)), b.shrink(((8, 16),)).mselect(0), b.shrink(((4, 32),)).mselect(0).shrink(((4, 12),))]:
      tracker = hcq2.DepsTracker(range(5))
      tracker.access_resources([(view, True)], 0)
      self.assertEqual(tracker.access_resources([(b.mselect(1), False)], 1), [])
      self.assertEqual(tracker.access_resources([(b.mselect(0).shrink(((16, 24),)), False)], 2), [])
      self.assertEqual(tracker.access_resources([(b.mselect(0).shrink(((12, 20),)), False)], 3), [0])

  def test_disjoint_write_preserves_dependencies(self):
    b = UOp.param(0, dtypes.uint8, 16, device="NULL")
    for write in (False, True):
      tracker = hcq2.DepsTracker(range(5))
      tracker.access_resources([(b.shrink(((0, 4),)), write)], 0)
      self.assertEqual(tracker.access_resources([(b.shrink(((4, 8),)), True)], 1), [])
      self.assertEqual(tracker.access_resources([(b.shrink(((0, 4),)), True)], 2), [0])

  def test_partial_write_preserves_dependencies(self):
    b = UOp.param(0, dtypes.uint8, 16, device="NULL")
    for write in (False, True):
      tracker = hcq2.DepsTracker(range(5))
      tracker.access_resources([(b, write)], 0)
      self.assertEqual(tracker.access_resources([(b.shrink(((4, 12),)), True)], 1), [0])
      self.assertEqual(tracker.access_resources([(b.shrink(((0, 4),)), True)], 2), [0])
      self.assertEqual(tracker.access_resources([(b.shrink(((12, 16),)), True)], 3), [0])
      self.assertEqual(tracker.access_resources([(b.shrink(((4, 12),)), False)], 4), [1])

  def test_write_waits_for_all_readers(self):
    b = UOp.param(0, dtypes.uint8, 16, device="NULL")
    tracker = hcq2.DepsTracker(range(5))
    self.assertEqual(tracker.access_resources([(b, False)], 0), [])
    self.assertEqual(tracker.access_resources([(b, False)], 1), [])
    self.assertEqual(tracker.access_resources([(b, True)], 2), [0, 1])
    self.assertEqual(tracker.access_resources([(b, False)], 3), [2])

  def test_write_waits_for_latest_reader_per_queue(self):
    b, tracker = UOp.param(0, dtypes.uint8, 16, device="NULL"), hcq2.DepsTracker("AABAA")
    for tag, view in enumerate([b, b, b, b.shrink(((0, 8),))]): self.assertEqual(tracker.access_resources([(view, False)], tag), [])
    self.assertEqual(tracker.access_resources([(b, True)], 4), [1, 2, 3])

  def test_aliases_do_not_wait_on_themselves(self):
    b = UOp.param(0, dtypes.uint8, 16, device="NULL")
    for whole, part in ((True, False), (False, True), (True, True)):
      tracker = hcq2.DepsTracker(range(5))
      tracker.access_resources([(b, True)], 0)
      self.assertEqual(tracker.access_resources([(b, whole), (b.shrink(((4, 12),)), part)], 1), [0])
      self.assertEqual(tracker.access_resources([(b.shrink(((4, 12),)), True)], 2), [1])

class TestBoundedProgress(unittest.TestCase):
  a, b, c = ("NULL", "COMPUTE:0"), ("NULL:1", "COPY:0"), ("NULL:2", "COMPUTE:0")

  def replay(self, lengths, waits, signals):
    # A stalled stream accepts at most two more commands. The host cannot reach another submit if this fills.
    plan = list(hcq2.submit_order(lengths, waits, signals))
    for _ in range(2):
      pc, submitted = dict.fromkeys(lengths, 0), dict.fromkeys(lengths, 0)
      for q, start, end in plan:
        self.assertEqual(start, submitted[q])
        for _ in range(start, end):
          submitted[q] += 1
          while True:
            for k in lengths:
              if pc[k] == submitted[k]: continue
              if any(pc[signals[t][0]] <= signals[t][1] for pos, t in waits.get(k, []) if pos == pc[k]): continue
              pc[k] += 1
              break
            else: break
          self.assertLessEqual(submitted[q] - pc[q], 2)
      self.assertEqual(pc, lengths)
      self.assertEqual(submitted, lengths)
    return [q for q, _, _ in plan]

  def test_cross_device_long_producer_and_ties(self):
    for producer, consumer in [(16, 4), (8, 8), (80, 90)]:
      order = self.replay({self.b:consumer, self.a:producer}, {self.b:[(0, 1)]}, {1:(self.a, producer - 1)})
      self.assertEqual(order, [self.a, self.b])

  def test_shortest_ready_then_stable_tie(self):
    self.assertEqual(self.replay({self.a:10, self.b:4, self.c:4}, {}, {}), [self.b, self.c, self.a])

  def test_reciprocal_waits_split_without_dropping_commands(self):
    waits = {self.a:[(5, 2)], self.b:[(0, 1)]}
    self.assertEqual(self.replay({self.a:80, self.b:80}, waits, {1:(self.a, 4), 2:(self.b, 60)}), [self.a, self.b, self.a])

  def test_impossible_cycle_fails_before_blocking(self):
    with self.assertRaisesRegex(RuntimeError, "cycle"):
      self.replay({self.a:10, self.b:10}, {self.a:[(0, 2)], self.b:[(0, 1)]}, {1:(self.a, 4), 2:(self.b, 4)})

  def test_profiled_batch_and_replay(self):
    with Context(DEV="NULL"):
      x = chain_input()
      for profile in (False, True):
        batch = scheduled(chain(chain(x, 16).to("NULL:1"), 12), profile=profile)[0]
        self.assertGreater(len(queues(batch)), 1)
        self.assertEqual(len(calls(batch)), (3 if profile else 1) * len(batch.arg.hcq.kernels))
        self.assertTrue(all(bool(k[3]) == profile for k in batch.arg.hcq.kernels))
        for _ in range(2):
          _, left, times = run(batch)
          self.assertFalse(any(left.values()))
          self.assertTrue(all(t == T + 1 for t in times.values()))

class TestHCQ2Schedule(unittest.TestCase):
  def setUp(self):
    self.enterContext(Context(DEV="NULL"))
    self.x = Tensor.ones(4).contiguous().realize()

  def check(self, batch:UOp) -> UOp: # what every batch promises
    cs = calls(batch)
    for prio in rotations(batch):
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

  def scheduled(self, *ts:Tensor) -> list[UOp]: return [self.check(b) for b in scheduled(*ts)]
  def batch(self, *ts:Tensor) -> UOp: return unwrap(self.scheduled(*ts)[0])
  def kernels(self, batch:UOp) -> list[str]:
    return ["kernel" if c.op is Ops.CALL else "exec_barrier" for c in queues(batch)[("NULL", "COMPUTE:0")]
            if c.op is Ops.CALL or (c.op is Ops.BARRIER and c.arg is None)]

  def test_kernels_run_in_order(self): self.assertEqual(orders(self.batch(chain(self.x, 3))), {(0, 1, 2)})

  def test_exec_barrier(self):
    self.assertEqual(self.kernels(self.batch(chain(self.x, 3))), ["kernel", "exec_barrier", "kernel", "exec_barrier", "kernel"])
    a = (self.x + 1).contiguous()
    self.assertEqual(self.kernels(self.batch((a + 1).contiguous(), (a + 2).contiguous())), ["kernel", "exec_barrier", "kernel", "kernel"])

  def test_exec_barrier_after_native_write(self):
    # D's store keeps outs from defaulting to every buffer
    def kernel(C:UOp, D:UOp) -> UOp: return UOp.group(UOp.native("{0}[0] += 1;", fmt=True).call(C), D[0].store(1)).sink(arg=KernelInfo())
    c, d = Tensor.custom_kernel(Tensor.zeros(1).contiguous(), Tensor.empty(1), fxn=kernel)[:2]
    self.assertEqual(self.kernels(self.batch((c + 1).contiguous(), d)), ["kernel", "exec_barrier", "kernel", "exec_barrier", "kernel"])

  def test_a_copy_waits_for_the_kernel_when_the_scalar_is_first(self):
    n, B = Tensor(Variable("n", 0, 10, dtypes.int).bind(5)), Tensor.ones(4, dtype=dtypes.int).contiguous().realize()
    b = self.batch(Tensor.custom_kernel(n, Tensor.empty(4, dtype=dtypes.int), B, fxn=add_n)[1].to("NULL:1"))
    kernel = next(i for i, c in enumerate(calls(b)) if c.body.op is Ops.PROGRAM)
    self.assertEqual({o[0] for o in orders(b)}, {kernel})

  def test_lanes_of_a_sharded_kernel_do_not_wait_for_each_other(self):
    s = Tensor.ones(8).contiguous().realize().shard(("NULL", "NULL:1"), axis=0).contiguous().realize()
    b = self.batch((s + 1).contiguous())
    self.assertEqual(orders(b), {(0, 1), (1, 0)})
    self.assertEqual(len([x for x in run(b, done={"NULL": T - 1})[0] if isinstance(x, int)]), 1)

  def test_a_device_without_a_copy_queue_copies_with_a_kernel(self):
    with patch.dict(Device["NULL"].props, {"copy": 0}):
      b = self.batch((self.x.to("NULL:1") + 1).contiguous())
    self.assertTrue(all(c.body.op is Ops.PROGRAM for c in calls(b)))
    self.assertEqual(orders(b), {(0, 1)})

  def test_copy_kernel_to_host_runs_on_source(self):
    with patch.dict(Device["NULL"].props, {"copy": 0}):
      b = self.batch(self.x.to("CPU"))
    copy, = calls(b)
    self.assertIn(copy, queues(b)[("NULL", "COMPUTE:0")])

  def test_a_host_kernel_splits_the_batch(self):
    self.assertEqual(len(self.scheduled(((self.x + 1).contiguous().to("PYTHON") + 2).contiguous().to("NULL") + 3)), 2)

  # a driver can block the host once a queue is full: a queue waiting on a queue submitted after it must not be long
  def test_a_long_producer_is_submitted_before_its_short_consumer(self):
    order = list(queues(self.batch(chain(self.x, 16).to("NULL:1"))))
    self.assertLess(order.index(("NULL", "COMPUTE:0")), order.index(("NULL", "COPY:0")))

  def test_a_long_consumer_is_submitted_after_its_short_producer(self):
    y = Tensor.ones(4, device="NULL:1").contiguous().realize()
    order = list(queues(self.batch(chain((y + 1).contiguous() + self.x.to("NULL:1"), 16))))
    self.assertLess(order.index(("NULL", "COPY:0")), order.index(("NULL:1", "COMPUTE:0")))

  def test_batches_of_real_workloads_are_well_formed(self):
    t = Tensor.ones(6).contiguous().realize().shard(("NULL", "NULL:1", "NULL:2"), axis=0)
    self.scheduled((t + 1).sum(0).contiguous())
    self.scheduled((self.x.to("NULL:1") + 1).to("NULL:2").contiguous().to("NULL") + 1)

class TestHCQ2Profile(unittest.TestCase):
  def setUp(self): self.enterContext(Context(DEV="NULL"))

  def test_profiling_reports_a_range_per_kernel(self, n=2):
    x = Tensor.ones(4).contiguous().realize()
    with Context(PROFILE=1):
      seen = len(Compiled.profile_events)
      chain(x, n).realize()
      Device["NULL"].synchronize()
    (ev,) = [e for e in Compiled.profile_events[seen:] if isinstance(e, ProfileGraphEvent)]
    ranges = [(ev.sigs[e.st_id], ev.sigs[e.en_id]) for e in ev.ents]
    self.assertEqual([e.device for e in ev.ents], ["NULL"] * n)
    self.assertEqual([en - st for st, en in ranges], [1] * n, "NULL emulates 1us per kernel")
    self.assertEqual(ranges, sorted(ranges))

  def test_slots_addressed_by_the_device(self):
    pm = PatternMatcher([(UPat((Ops.LOAD, Ops.STORE), src=(UPat(Ops.INDEX, src=(UPat.var("buf"), UPat())),), allow_any_len=True),
                          lambda buf: buf.getaddr(host_of("NULL")) if is_slots(buf) else None)])
    with patch.object(Compiled, "pm_lower", pm + Compiled.pm_lower): self.test_profiling_reports_a_range_per_kernel(n=3)

class TestHCQ2Link(unittest.TestCase):
  def setUp(self): self.enterContext(Context(DEV="NULL"))

  def test_eager_templates_compile_once(self): self.assertIs(compiled_chain(3)[1], compiled_chain(3)[1])

  def test_eager_templates_are_exportable(self):
    template = compiled_chain(3)[1]
    for u in template.toposort(enter_calls=True):
      if isinstance(u.arg, ParamArg): self.assertTrue(u.arg.buffer is None and u.arg.val is None, f"runtime state in {u}")
    self.assertIs(parse_uir(render_uir(template)), template)

  def test_repeated_word_loops(self): # for (i..10) cmdbuf[off[i]] = var
    var, offs = UOp.alloc((1,), dtypes.uint32, device="CPU", name="var"), [4 * i * i + (i == 2) for i in range(10)]
    var = hcq2.patch(var, [], bytes(4)) # initialize at link: the allocator may return a reused buffer
    cmdbuf, rows = UOp.alloc((offs[-1] + 4,), dtypes.u8, device="CPU", name="cmdbuf_copy_0"), [(o, var.index(0).load()) for o in offs]
    lowered = lower_hcq(var.after(hcq2.patch(cmdbuf, hcq2.loopify_patches(rows), bytes(offs[-1] + 4))).index(0).store(var.index(0).load() + 1))
    self.assertEqual(len([u for u in lowered.src[0].without_after.src[0].toposort() if u.op is Ops.RANGE]), 1)
    linked = link_linear(lower_and_compile(lowered))
    args = zip(lowered.src[0].without_after.src[1:], linked.src[0].without_after.src[1:])
    cmdbuf = next(b.buffer for p, b in args if p.without_after.arg.name == "cmdbuf_copy_0")
    for step in range(3):
      run_linear(linked, jit=True)
      self.assertEqual([cmdbuf.host.view(o, 4, fmt="I")[0] for o in offs], [step] * 10)

if __name__ == "__main__":
  unittest.main()
