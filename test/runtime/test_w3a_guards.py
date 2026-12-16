from tinygrad import Context, UOp, dtypes, Device
from tinygrad.codegen import to_program_key
from tinygrad.codegen.opt.heuristic import _mv_batch_ok
from tinygrad.renderer.cstyle import CUDARenderer, MetalRenderer

def test_batch_and_key():
  def key(): return to_program_key(UOp.const(1), Device[Device.DEFAULT].renderer)
  with Context(W3A=1, MV_REUSE=8, MV_MAX_BATCH=-1):
    assert [_mv_batch_ok(n) for n in (1,8,9,2*4,3*3)] == [True,True,False,True,False]
    assert not _mv_batch_ok(UOp.variable("m",1,9).vmax)
    old = key()
    with Context(MV_MAX_BATCH=9): assert _mv_batch_ok(9) and old != key()
    with Context(MV_REUSE=4): assert not _mv_batch_ok(8) and old != key()
    with Context(W3A=0): assert old != key()

def test_widths_and_alignment():
  with Context(W3A=1):
    cuda, metal = object.__new__(CUDARenderer), object.__new__(MetalRenderer)
    assert cuda.vector_widths(dtypes.int8) == (16,8,4,2) and metal.vector_widths(dtypes.int8) == (4,2)
    assert "case 15:" in cuda.render_vector_prefix(dtypes.int8,16)
    for offset in range(1,16):
      p = UOp.param(0,dtypes.uint8,32,align=offset & -offset)
      assert p.param_like(1).arg.align == offset & -offset
