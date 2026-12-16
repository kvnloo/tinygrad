import unittest
import numpy as np
import torch
from tinygrad import Tensor, Device, dtypes
from tinygrad.helpers import Context, GlobalCounters

def norm(x,w):
  return x*(x.square().mean(-1,keepdim=True)+1e-6).rsqrt()*w

def ops(x,w):
  return [norm(x,w), x.softmax(-1), x.layernorm()]

class TestRow(unittest.TestCase):
  def test_counts(self):
    for b in (1,8,32,128,512):
      for d in (1024,2048,4096,8192,14336,3072,5120,6144):
        for dt in (dtypes.float,dtypes.half,dtypes.bfloat16):
          x,w = Tensor.empty(b,d,dtype=dt).realize(), Tensor.empty(d,dtype=dt).realize()
          with self.subTest(b=b,d=d,dt=dt):
            for switch,expected in [(0,[2,3,3]),(1,[1,1,1])]:
              if Device.DEFAULT=='CUDA' and b==1 and d*dt.itemsize>32768: expected=[2,3,3]
              with Context(FUSE_ROW=switch):
                self.assertEqual([len(y.schedule_linear().src) for y in ops(x,w)],expected)

  def test_reject(self):
    def rejected(y,*others):
      self.assertFalse(any(k.src[0].arg.name=='fused_row' for k in y.schedule_linear(*others).src))
    for d in (1000,1536,16384,32768):
      rejected(Tensor.empty(8,d).realize().softmax(-1))
    x=Tensor.empty(8,4096).realize()
    r=x.sum(-1,keepdim=True)
    rejected(x+r.flip(0))
    rejected(x+r,r)
    rejected(x+x.flip(0).sum(-1,keepdim=True))
    rejected(x.assign(x+r))

  @unittest.skipIf(Device.DEFAULT=='NULL','schedule only')
  def test_numeric(self):
    torch.manual_seed(71)
    for b in (1,8):
      for d in (1024,2048,4096,8192,14336,3072,5120,6144):
        for dt,tol in [('float32',1e-4),('float16',.002),('bfloat16',.02)]:
          dtype=getattr(torch,dt)
          x=torch.randn(b,d).to(dtype)
          w=torch.randn(d).to(dtype)
          tx,tw=[Tensor(a.float().numpy()).cast(getattr(dtypes,dt)).realize() for a in (x,w)]
          refs=[x*(x.square().mean(-1,keepdim=True)+1e-6).rsqrt()*w, x.softmax(-1), torch.nn.functional.layer_norm(x,(d,))]
          for kind,y,ref in zip(('rms','softmax','layer'),ops(tx,tw),refs):
            with self.subTest(b=b,d=d,dt=dt,kind=kind):
              n=GlobalCounters.kernel_count
              y.realize()
              fallback=Device.DEFAULT=='CUDA' and b==1 and d*x.element_size()>32768
              self.assertEqual(GlobalCounters.kernel_count-n,(2 if kind=='rms' else 3) if fallback else 1)
              np.testing.assert_allclose(y.float().numpy(),ref.float().numpy(),rtol=tol,atol=tol,equal_nan=False)

if __name__=='__main__': unittest.main()
