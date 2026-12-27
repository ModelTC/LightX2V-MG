# SPDX-License-Identifier: Apache-2.0
from functools import lru_cache

import torch

from .flash_attn import flash_attention


def clear_cache():
    _sparse_layout.cache_clear()


def sink_attention(q, k, v, sinks, used_tokens, softmax_scale):
    used = used_tokens or len(q)
    out = flash_attention(q[:used], k[:used], v[:used], softmax_scale, sink=sinks)
    return torch.nn.functional.pad(out, (0, 0, 0, 0, 0, len(q) - used)) if used < len(q) else out


@lru_cache(maxsize=2)
def _sparse_layout(q_ranges, k_ranges, heads):
    # Refiner video blocks are at most 8x4x4. Pad each one independently for CNNL.
    block = 128
    windows = {}
    for (start, end), span in zip(q_ranges.tolist(), k_ranges.tolist()):
        windows.setdefault((start, end), []).append(span)
    (video, _), ((_, valid),) = windows.popitem()
    blocks = list(windows)
    blocks.extend((lo, min(valid, lo + block)) for lo in range(video, valid, block))
    index = {lo: i for i, (lo, _) in enumerate(blocks)}
    index[valid] = len(blocks)
    spans = [[i for lo, hi in visible for i in range(index[lo], index[hi])] for visible in windows.values()]
    counts = torch.tensor(list(map(len, spans)), dtype=torch.int32)
    stride = int(counts.max())
    sparse = torch.tensor([row + [0] * (stride - len(row)) for row in spans], dtype=torch.int32)
    starts, ends = torch.tensor(blocks).T
    lengths = (ends - starts).int()
    slots = torch.arange(block)
    order = (starts[:, None] + slots).clamp_max_(valid - 1).flatten()
    restore = (slots < lengths[: len(spans), None]).flatten().nonzero().flatten()
    device = q_ranges.device
    indices, counts = (t.to(device)[None, None].expand(1, heads, *t.shape).contiguous() for t in (sparse, counts))
    return video, valid, order.to(device), restore.to(device), indices, counts, lengths.to(device)


def block_attention(q, k, v, q_ranges, k_ranges, softmax_scale):
    video, valid, order, restore, indices, counts, lengths = _sparse_layout(q_ranges, k_ranges, q.size(1))
    query = q.index_select(0, order[: counts.size(-1) * 128])
    keys, values = (x.index_select(0, order) for x in (k, v))
    result = flash_attention(
        query,
        keys,
        values,
        softmax_scale,
        q2k_block_idx=indices,
        q2k_block_num=counts,
        variable_block_sizes=lengths,
        q_block_size=128,
        k_block_size=128,
    )
    out = torch.empty_like(q)
    out[:video] = result.index_select(0, restore)
    out[video:] = flash_attention(q[video:], k[:valid], v[:valid], softmax_scale)
    return out
