def _steps(got, ref, bits):
  def o(u): return (1 << (bits-1)) - u if u & (1 << (bits-1)) else u
  return abs(o(int(got)) - o(int(ref)))
