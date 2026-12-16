import numpy as np
import pytest
from tinygrad import Tensor, Context
from tinygrad.llm.gguf import gguf_shard

def test_full_q8():
  rng = np.random.default_rng(17)
  scales = np.array([0,1,-2,0.125,0.5,1.5,2,0.75], dtype="<f2").reshape(8,1)
  values = rng.integers(-128,128,(8,32),dtype=np.int8)
  values[:,0:2] = [-128,127]
  gold = (scales.astype(np.float32)*values).reshape(4,64)
  raw = np.c_[scales.view(np.uint8),values.view(np.uint8)].flatten()
  for offset in (0,1,2,15):
    data = Tensor(np.pad(raw,(offset,0))).realize()[offset:]
    for axis in (None,0,1):
      for loader,schedule in ((0,0),(1,0),(0,1),(1,1)):
        with Context(GGUF_Q8_ALIGNED=loader,GGUF_Q8_SCHEDULE=schedule,W3A=1):
          out = gguf_shard({"w":(data,(4,64),8)},("CPU","CPU:1"),{} if axis is None else {"w":axis})["w"]
          np.testing.assert_array_equal(out.numpy(),gold)

def test_bad_blocks():
  with Context(GGUF_Q8_ALIGNED=1):
    for n,size in ((31,34),(32,33),(32,35),(0,0)):
      with pytest.raises(ValueError): gguf_shard({"w":(Tensor.empty(size),(1,n),8)},("CPU","CPU:1"))
    with pytest.raises(ValueError): gguf_shard({},())
    with pytest.raises(ValueError): gguf_shard({"w":(Tensor.empty(34),(1,32),8)},("CPU",),repeats={"w":0})
