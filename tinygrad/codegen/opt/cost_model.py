# Analytical GPU cost model for kernel-shape selection (O41). Pure functions over a per-arch occupancy table: no ContextVar, no flags.
# It replaces the hand-set TC_CTA_GUARD thresholds with quantities derived from the hardware limits that the thresholds were tuned against.
from dataclasses import dataclass
from tinygrad.helpers import round_up

@dataclass(frozen=True)
class GPUModel:
  n_sm: int
  max_threads_sm: int  # resident threads per SM
  max_blocks_sm: int   # resident blocks per SM

# CUDA parts the fork has measured on (A100 sm_80 = 108 SMs, L4 sm_89 = 58 SMs); unknown arch -> None -> the generic heuristic is kept
_CUDA = {"sm_75": GPUModel(40, 1024, 16),
         "sm_80": GPUModel(108, 2048, 32), "sm_86": GPUModel(84, 1536, 16),
         "sm_89": GPUModel(58, 1536, 24), "sm_90": GPUModel(132, 2048, 32)}

def gpu_model(arch:str|None) -> GPUModel|None: return _CUDA.get(arch or "")

def occupancy(m:GPUModel, block_threads:int) -> float:
  """fraction of the thread slots of an SM that blocks of block_threads can keep resident (limited by blocks/SM and threads/SM)"""
  return min(m.max_blocks_sm, m.max_threads_sm // block_threads) * block_threads / m.max_threads_sm

def flat_block_candidates(m:GPUModel|None, sizes=(128, 64)) -> list[int]:
  """local sizes for a reduce-free, single-local-axis (flat elementwise) kernel, best first: highest occupancy, then the widest block
  (fewer blocks to launch). 32-thread blocks cap an A100 SM at 32 blocks = 1024 of 2048 threads, so they lose to 64/128."""
  if m is None: return []
  return sorted(sizes, key=lambda s: (-occupancy(m, s), -s))

def wave_fill(grid:int, m:GPUModel, ctas_per_sm:int) -> float:
  """fraction of the CTA slots of the last wave that a grid fills (1.0 = no tail)"""
  return grid / round_up(grid, ctas_per_sm * m.n_sm)

def gemm_tile_score(M:int, N:int, bm:int, bn:int, m:GPUModel, ctas_per_sm:int) -> float:
  """relative GEMM CTA-tile throughput: operand reuse (output elements per loaded element, bm*bn/(bm+bn)) x wave fill"""
  return (bm * bn / (bm + bn)) * wave_fill(-(-M // bm) * -(-N // bn), m, ctas_per_sm)
