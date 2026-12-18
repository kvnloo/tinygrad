"""Paged KV cache with a block table, for continuous batching inside one TinyJit graph (O45).

Every shape is static: the pool is (2, n_pages, Hkv, page, D), the block table is (B, P) int, positions and an
active mask are (B,) tensors. Admitting, evicting or growing a sequence changes only tensor *data*, so the jitted
step never recompiles. Reads gather P pages per row and mask by length, so cost is O(B*P*page), not O(len).
"""
from tinygrad import Tensor, dtypes

class PagedKV:
  def __init__(self, n_pages:int, page:int, n_kv_heads:int, head_dim:int, dtype=dtypes.float32):
    self.n_pages, self.page, self.dtype = n_pages, page, dtype
    self.pool = Tensor.zeros(2, n_pages, n_kv_heads, page, head_dim, dtype=dtype).contiguous().realize()

  def write(self, k:Tensor, v:Tensor, table:Tensor, pos:Tensor, active:Tensor) -> None:
    """k, v: (B, Hkv, 1, D). table: (B, P) int pages. pos: (B,) int token index. active: (B,) bool.
    Active rows must own distinct pages, a free row writes nothing."""
    B = k.shape[0]
    page_id = table.gather(1, (pos // self.page).reshape(B, 1)).reshape(B)
    sel = (Tensor.arange(self.n_pages).reshape(1, -1) == page_id.reshape(B, 1)) & active.reshape(B, 1)  # (B, N)
    off = Tensor.arange(self.page).reshape(1, -1) == (pos % self.page).reshape(B, 1)  # (B, page)
    m = (sel.reshape(B, self.n_pages, 1) & off.reshape(B, 1, self.page))  # (B, N, page)
    kv = Tensor.stack(k, v).cast(self.dtype)  # (2, B, Hkv, 1, D)
    # (2, B, N, Hkv, page, D): only the (page, offset) cell of each row is nonzero
    val = (m.reshape(1, B, self.n_pages, 1, self.page, 1) * kv.reshape(2, B, 1, kv.shape[2], 1, kv.shape[4])).sum(1)
    self.pool.assign(m.any(0).reshape(1, self.n_pages, 1, self.page, 1).where(val, self.pool)).realize()

  def attend(self, q:Tensor, table:Tensor, pos:Tensor) -> Tensor:
    """q: (B, H, 1, D). Attends to tokens [0, pos] of each row (the new token must already be written)."""
    B, P = table.shape
    kv = self.pool[:, table]  # (2, B, P, Hkv, page, D)
    kv = kv.permute(0, 1, 3, 2, 4, 5).reshape(2, B, kv.shape[3], P * self.page, kv.shape[5])
    mask = (Tensor.arange(P * self.page).reshape(1, 1, 1, -1) <= pos.reshape(B, 1, 1, 1))
    return q.scaled_dot_product_attention(kv[0], kv[1], attn_mask=mask, enable_gqa=True)

  def step(self, q:Tensor, k:Tensor, v:Tensor, table:Tensor, pos:Tensor, active:Tensor) -> Tensor:
    self.write(k, v, table, pos, active)
    return self.attend(q, table, pos)
