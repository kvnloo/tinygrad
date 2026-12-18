from dataclasses import dataclass
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes

def unpack_lanes(t:Tensor, bits:int) -> Tensor:
  """Split each byte into 8//bits lanes, low lane first. Output is lane-major: all lane 0s, then all lane 1s (ggml layout)."""
  return (t.unsqueeze(-1) >> Tensor.const(tuple(i*bits for i in range(8//bits)), t.dtype)).bitwise_and(0xff >> (8-bits)).transpose(-1, -2).flatten(-2)

def e8m0_to_float(e:Tensor, device) -> Tensor:
  e = e.cast(dtypes.uint32)
  small = Tensor.const((0x00200000, 0x00400000), dtypes.uint32).to(device, force=True)[e.clip(0, 1).cast(dtypes.int32)]  # e < 2 is subnormal
  return (e < 2).where(small, (e - 1) * 0x00800000).bitcast(dtypes.float32)

@dataclass(frozen=True)
class PackedFormat:
  """A block of `block` elements stored as [scale][codes]; element = (lut[code] or code-bias) * scale."""
  bits: int
  block: int
  scale: str  # "f16" (2 bytes) or "e8m0" (1 byte)
  bias: int = 0
  lut: tuple[int, ...]|None = None
  @property
  def scale_bytes(self) -> int: return {"f16": 2, "e8m0": 1}[self.scale]
  @property
  def nbytes(self) -> int: return self.scale_bytes + self.block * self.bits // 8
  def decode(self, blocks:Tensor) -> Tensor:
    """blocks: (n, nbytes) uint8 -> (n, block) float32"""
    sb = self.scale_bytes
    d = blocks[:, :sb].bitcast(dtypes.float16).cast(dtypes.float32) if self.scale == "f16" else e8m0_to_float(blocks[:, :sb], blocks.device)
    codes = unpack_lanes(blocks[:, sb:], self.bits) if self.bits < 8 else blocks[:, sb:]
    if self.lut is not None: v = Tensor.const(self.lut, dtypes.float32).to(blocks.device, force=True)[codes]
    else: v = codes.bitcast(dtypes.int8) - self.bias
    return v * d

Q4_0 = PackedFormat(4, 32, "f16", bias=8)
Q8_0 = PackedFormat(8, 32, "f16")
MXFP4 = PackedFormat(4, 32, "e8m0", lut=(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12))
