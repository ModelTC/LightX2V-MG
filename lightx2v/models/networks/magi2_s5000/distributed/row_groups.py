"""Process groups for attention over a CP wider than its heads split (ported from the online gaga4 evaluators).

On two S5000 nodes (CP 16) the SR's 24 q heads split 8 ways by Ulysses inside a node and 2 ways by query rows
across the nodes; the base's 64 heads split over the whole CP and need no rows split.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch.distributed as dist

from lightx2v.models.networks.magi2_s5000.distributed import psm


def cp_grid(size: int) -> Optional[tuple[dist.ProcessGroup, dist.ProcessGroup]]:
    """The CP groups of *size* consecutive ranks and the groups across them, None for the whole CP. The mesh is
    stashed on the way back (psm.mesh_scope), so a second call reuses the same groups: a second device group over
    the same ranks hung MCCL's first all-to-all on S5000 (online note). Call collectively from all ranks."""
    cp = psm.get_world_size("cp")
    if size <= 0 or cp % size:
        raise ValueError(f"cp groups of {size} do not divide the cp {cp}")
    if size == cp:
        return None
    if cp != dist.get_world_size():
        raise NotImplementedError(f"cp groups of {size} need the cp {cp} to hold every rank (dp 1)")
    dist.barrier()
    with psm.mesh_scope("tp-cp-pp-dp", [1, size, 1, -1]):
        return psm.get_parallel_group("cp"), psm.get_parallel_group("dp")


def head_row_groups(heads: int) -> Optional[tuple[dist.ProcessGroup, dist.ProcessGroup]]:
    """The groups that split attention of *heads* by heads and query rows: CP groups of the largest size dividing
    both the heads and the CP, and the ranks across them. None when that is the whole CP."""
    cp = psm.get_world_size("cp")
    size = math.gcd(heads, cp)
    # Test hook: force that many query-row ways (e.g. 2 on one node runs Ulysses 4 x rows 2) to check the rows path
    # against the plain Ulysses run without a second node.
    forced = int(os.environ.get("MAGI2_ATTN_ROWS_WAYS", "0") or 0)
    if forced > 1:
        if cp % forced or heads % (cp // forced):
            raise ValueError(f"MAGI2_ATTN_ROWS_WAYS={forced} does not split cp {cp} with {heads} heads")
        size = cp // forced
    return cp_grid(size)


def node_tp_group() -> dist.ProcessGroup:
    """This rank's node's ranks as one group: WORLD on one node, else the node-local CP group of cp_grid (built once
    and shared with the attention row split). Call collectively from all ranks."""
    local = int(os.environ.get("LOCAL_WORLD_SIZE", dist.get_world_size()))
    if local >= dist.get_world_size():
        return dist.group.WORLD
    return cp_grid(local)[0]
