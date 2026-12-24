# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2025 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Parallel state management via ParallelStateManager singleton."""

from __future__ import annotations

import contextlib
import itertools
import os
from dataclasses import dataclass
from datetime import timedelta
from typing import Iterator, List, Optional

import torch.distributed as dist

from lightx2v.models.networks.magi2_s5000.common import envs

# ---------------------------------------------------------------------------
# Rank math utilities (unchanged from original Megatron-derived logic)
# ---------------------------------------------------------------------------


def generate_masked_orthogonal_rank_groups(world_size: int, parallel_size: List[int], mask: List[bool]) -> List[List[int]]:
    """Generate orthogonal parallel groups based on the parallel size and mask.

    Arguments:
        world_size (int): world size
        parallel_size (List[int]): The parallel size of each orthogonal parallel type.
        mask (List[bool]): Controls which parallel dims the generated groups represent.
    """

    def prefix_product(a: List[int], init=1) -> List[int]:
        r = [init]
        for v in a:
            init = init * v
            r.append(init)
        return r

    def inner_product(a: List[int], b: List[int]) -> int:
        return sum([x * y for x, y in zip(a, b)])

    def decompose(index, shape, stride=None):
        if stride is None:
            stride = prefix_product(shape)
        idx = [(index // d) % s for s, d in zip(shape, stride)]
        assert sum([x * y for x, y in zip(idx, stride[:-1])]) == index
        return idx

    masked_shape = [s for s, m in zip(parallel_size, mask) if m]
    unmasked_shape = [s for s, m in zip(parallel_size, mask) if not m]

    global_stride = prefix_product(parallel_size)
    masked_stride = [d for d, m in zip(global_stride, mask) if m]
    unmasked_stride = [d for d, m in zip(global_stride, mask) if not m]

    group_size = prefix_product(masked_shape)[-1]
    num_of_group = world_size // group_size

    ranks = []
    for group_index in range(num_of_group):
        decomposed_group_idx = decompose(group_index, unmasked_shape)
        rank = []
        for rank_in_group in range(group_size):
            decomposed_rank_idx = decompose(rank_in_group, masked_shape)
            rank.append(
                inner_product(decomposed_rank_idx, masked_stride) + inner_product(decomposed_group_idx, unmasked_stride)
            )
        ranks.append(rank)
    return ranks


class RankGenerator:
    def __init__(self, tp: int, dp: int, pp: int, cp: int, order: str) -> None:
        self.tp = tp
        self.dp = dp
        self.pp = pp
        self.cp = cp
        self.world_size = tp * dp * pp * cp

        self.name_to_size = {"tp": self.tp, "pp": self.pp, "dp": self.dp, "cp": self.cp}
        order = order.lower()
        for name in self.name_to_size.keys():
            if name not in order and self.name_to_size[name] != 1:
                raise RuntimeError(
                    f"The size of ({name}) is ({self.name_to_size[name]}), but you haven't specified the order ({order})."
                )
            elif name not in order:
                order = order + "-" + name

        self.order = order
        self.ordered_size = [self.name_to_size[token] for token in order.split("-")]

    def get_mask(self, order: str, token: str):
        ordered_token = order.split("-")
        token = token.split("-")
        mask = [False] * len(ordered_token)
        for t in token:
            mask[ordered_token.index(t)] = True
        return mask

    def get_ranks(self, token):
        """Get rank group by input token (e.g. "tp", "tp-cp", "dp-cp")."""
        mask = self.get_mask(self.order, token)
        ranks = generate_masked_orthogonal_rank_groups(self.world_size, self.ordered_size, mask)
        return ranks


# ---------------------------------------------------------------------------
# Generic RankGenerator that works with arbitrary token names
# ---------------------------------------------------------------------------


class GenericRankGenerator:
    """Like RankGenerator but for arbitrary token names (not hardcoded tp/dp/pp/cp)."""

    def __init__(self, tokens: List[str], sizes: List[int], order: str) -> None:
        self.tokens = tokens
        self.sizes = sizes
        self.order = order
        self.world_size = 1
        for s in sizes:
            self.world_size *= s
        self.ordered_tokens = order.split("-")
        self.ordered_sizes = [sizes[tokens.index(t)] for t in self.ordered_tokens]

    def get_ranks(self, token: str) -> List[List[int]]:
        """Get rank groups for a compound token like 'ep' or 'ep-edp'."""
        ordered_tokens = self.ordered_tokens
        query_tokens = token.split("-")
        mask = [t in query_tokens for t in ordered_tokens]
        return generate_masked_orthogonal_rank_groups(self.world_size, self.ordered_sizes, mask)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class _MeshInfo:
    group: Optional[dist.ProcessGroup]
    global_ranks: List[int]
    size: int
    rank: int


@dataclass
class _OrthogonalSet:
    order: str
    tokens: List[str]
    sizes: List[int]
    timeout: timedelta = timedelta(minutes=35)


def _rank_generator(orth: _OrthogonalSet) -> RankGenerator | GenericRankGenerator:
    """The rank layout of a mesh set: RankGenerator for the standard tp/dp/pp/cp tokens, GenericRankGenerator else."""
    if all(t in {"tp", "dp", "pp", "cp"} for t in orth.tokens):
        name_to_size = dict(zip(orth.tokens, orth.sizes))
        return RankGenerator(
            tp=name_to_size.get("tp", 1),
            dp=name_to_size.get("dp", 1),
            pp=name_to_size.get("pp", 1),
            cp=name_to_size.get("cp", 1),
            order=orth.order,
        )
    return GenericRankGenerator(tokens=orth.tokens, sizes=orth.sizes, order=orth.order)


# ---------------------------------------------------------------------------
# ParallelStateManager
# ---------------------------------------------------------------------------


# MAGI2_SHARE_GROUPS (default 1): groups over the same ranks share one ProcessGroup, and a group over every rank is
# WORLD. MCCL holds about 0.7 GiB of device buffers per communicator (S5000, default MCCL_BUFFSIZE), and the meshes
# build one group per token subset, so one node's cp / ep / text-TP / dense-FSDP groups were separate communicators
# over the same 8 ranks; a second device group over the same ranks has also hung MCCL's first all-to-all (row_groups).
SHARE_GROUPS = os.environ.get("MAGI2_SHARE_GROUPS", "1") != "0"
_GROUPS_BY_RANKS: dict = {}


def group_for_ranks(ranks: List[int], name: str, timeout: Optional[timedelta] = None) -> dist.ProcessGroup:
    """The process group over *ranks* (what ``dist.new_group`` returns: a non-member gets its placeholder), named
    *name* for its members when it is new. With SHARE_GROUPS an earlier group over the same ranks, or WORLD, is
    returned instead. Call collectively from all ranks, in the same order."""
    key = tuple(ranks)
    if SHARE_GROUPS:
        if len(key) == dist.get_world_size() and key == tuple(range(len(key))):
            return dist.group.WORLD
        if key in _GROUPS_BY_RANKS:
            return _GROUPS_BY_RANKS[key]
    group = dist.new_group(list(ranks), timeout=timeout) if timeout is not None else dist.new_group(list(ranks))
    if dist.get_rank() in ranks:
        name_process_group(group, name)
    _GROUPS_BY_RANKS[key] = group
    return group


def name_process_group(group: dist.ProcessGroup, name: str) -> None:
    """Rename *group*, of which this rank is a member, to *name* before its first collective.

    A compiled graph calls its collectives by group name, and ``new_group`` names a group after how many the process
    created before it: a compile cache baked where other groups came first (the MoE SR alone, without the Base's)
    would call a group by another's name, or by none. Every rank of *group* must pass the same *name*, unique in the
    process and following from the group alone.
    """
    from torch.distributed import distributed_c10d as c10d

    c10d._unregister_process_group(group.group_name)
    group._set_group_name(name)
    c10d._world.pg_names[group] = name
    c10d._register_process_group(name, group)


def _group_name(order: str, sizes: List[int], mesh_name: str, ranks: List[int]) -> str:
    """A mesh group's name, e.g. ``ep-edp[4x2]/edp/0_4``: the sizes tell apart a mesh name's groups of the same ranks
    in two sets of one order, both kept (see activate_mesh)."""
    return f"{order}[{'x'.join(map(str, sizes))}]/{mesh_name}/{'_'.join(map(str, ranks))}"


class ParallelStateManager:
    """Singleton managing all orthogonal parallel group meshes.

    Usage:
        psm.create_parallel_group("tp-cp-pp-dp", [tp_size, cp_size, pp_size, dp_size])
        psm.create_parallel_group("ep-edp", [ep_size, edp_size])

        group = psm.get_parallel_group("cp")
        rank = psm.get_local_rank("tp")
        size = psm.get_world_size("tp-cp")
    """

    _instance: Optional["ParallelStateManager"] = None

    def __init__(self):
        self._meshes: dict[str, _MeshInfo] = {}
        self._orthogonal_sets: list[_OrthogonalSet] = []
        self._initialized = False
        # Mesh sets stashed (not destroyed) for later reuse, keyed by (order, sizes).
        # See activate_mesh.
        self._stashed: dict[tuple, tuple[dict[str, _MeshInfo], _OrthogonalSet]] = {}

    @classmethod
    def instance(cls) -> "ParallelStateManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def is_initialized(self) -> bool:
        return self._initialized

    def create_parallel_group(
        self,
        order: str,
        sizes: List[int],
        *,
        distributed_timeout_minutes: int = 35,
    ) -> None:
        """Create one orthogonal set of parallel groups.

        Args:
            order: Hyphen-separated tokens defining the mesh, e.g. "tp-cp-pp-dp".
                   Order is from innermost (fastest-varying) to outermost.
            sizes: Parallel size for each token in *order*. Exactly one entry
                   may be ``-1`` to auto-infer ``world_size // (product of the
                   other sizes)``.  All other entries must be positive integers.
            distributed_timeout_minutes: Timeout for group creation.
        """
        assert dist.is_initialized(), "torch.distributed must be initialized before creating parallel groups"

        tokens = order.split("-")
        assert len(tokens) == len(sizes), f"order has {len(tokens)} tokens but got {len(sizes)} sizes"

        world_size = dist.get_world_size()
        sizes = list(sizes)

        infer_indices = [i for i, s in enumerate(sizes) if s == -1]
        assert len(infer_indices) <= 1, f"At most one size can be -1 (auto-infer), got {len(infer_indices)}"
        if infer_indices:
            infer_idx = infer_indices[0]
            fixed_product = 1
            for i, s in enumerate(sizes):
                if i == infer_idx:
                    continue
                assert s > 0, f"parallel size must be positive, got sizes[{i}]={s} for token '{tokens[i]}'"
                fixed_product *= s
            assert world_size % fixed_product == 0, (
                f"world_size ({world_size}) must be divisible by the product of "
                f"fixed sizes ({fixed_product}) to auto-infer '{tokens[infer_idx]}'"
            )
            sizes[infer_idx] = world_size // fixed_product

        product = 1
        for s in sizes:
            product *= s
        assert product == world_size, f"Product of sizes ({product}) must equal world_size ({world_size}) for order '{order}'"

        timeout = timedelta(minutes=distributed_timeout_minutes)
        my_rank = dist.get_rank()

        orth_set = _OrthogonalSet(order=order, tokens=tokens, sizes=sizes, timeout=timeout)
        self._orthogonal_sets.append(orth_set)
        rg = _rank_generator(orth_set)

        # Generate all non-empty subsets of tokens as compound group names
        n = len(tokens)
        for r in range(1, n + 1):
            for subset in itertools.combinations(range(n), r):
                compound_tokens = [tokens[i] for i in subset]
                compound_name = "-".join(compound_tokens)

                if compound_name in self._meshes:
                    continue

                for ranks in rg.get_ranks(compound_name):
                    group = group_for_ranks(ranks, _group_name(order, sizes, compound_name, ranks), timeout)
                    if my_rank in ranks:
                        self._meshes[compound_name] = _MeshInfo(
                            group=group, global_ranks=ranks, size=len(ranks), rank=ranks.index(my_rank)
                        )

        self._initialized = True

    def get_parallel_group(self, name: str) -> dist.ProcessGroup:
        """Get process group by name (e.g. "cp", "tp-cp", "ep")."""
        self._validate_name(name)
        info = self._meshes[name]
        assert info.group is not None, f"parallel group '{name}' has no ProcessGroup (size=1?)"
        return info.group

    def get_local_rank(self, name: str = "") -> int:
        """Rank within the named group. Empty string -> LOCAL_RANK env var."""
        if name == "":
            return envs.LOCAL_RANK
        self._validate_name(name)
        return self._meshes[name].rank

    def get_world_size(self, name: str = "") -> int:
        """World size of the named group. Empty string -> global WORLD_SIZE."""
        if name == "":
            if dist.is_available() and dist.is_initialized():
                return dist.get_world_size()
            return envs.WORLD_SIZE
        self._validate_name(name)
        return self._meshes[name].size

    def get_global_ranks(self, name: str) -> List[int]:
        """All global ranks in this rank's group for the given name."""
        self._validate_name(name)
        return self._meshes[name].global_ranks

    # -- Topology switching --

    def activate_mesh(self, order: str, sizes: List[int], **create_kwargs) -> None:
        """Make the mesh set for *sizes* the active one, building it on first use.

        The alternative -- destroy_mesh followed by create_parallel_group -- frees the
        NCCL communicators, and compiled graphs hold their ProcessGroup as a baked-in
        constant, so a rebuilt group leaves cached graphs communicating on freed
        communicators. Here the outgoing groups are stashed rather than destroyed, so
        every object a graph captured stays valid and is restored on the way back.

        Sizes are resolved (``-1`` inferred) before keying, so equivalent requests hit
        the same stashed set.

        Call collectively from all ranks: building creates NCCL groups.
        """
        target = tuple(self._resolve_sizes(order, sizes))
        key = (order, target)
        current = next((o for o in self._orthogonal_sets if o.order == order), None)
        if current is not None:
            if tuple(current.sizes) == target:
                return
            self._stashed[(order, tuple(current.sizes))] = (self._unhook(order), current)
            self._orthogonal_sets.remove(current)

        stashed = self._stashed.pop(key, None)
        if stashed is not None:
            meshes, orth = stashed
            self._meshes.update(meshes)
            self._orthogonal_sets.append(orth)
            return

        self.create_parallel_group(order, list(target), **create_kwargs)

    def has_mesh(self, order: str) -> bool:
        """Whether a mesh set of ``order`` is active, at whatever sizes."""
        return any(o.order == order for o in self._orthogonal_sets)

    @contextlib.contextmanager
    def mesh_scope(self, order: str, sizes: List[int]) -> Iterator[None]:
        """The mesh set for *sizes* active inside, the one active before restored after (see activate_mesh).

        Lets one model run on its own sizes of a mesh, e.g. the MoE SR's ep-edp apart from Base's. Call collectively
        from all ranks: the first entry builds NCCL groups.
        """
        previous = next((list(o.sizes) for o in self._orthogonal_sets if o.order == order), None)
        self.activate_mesh(order, sizes)
        try:
            yield
        finally:
            if previous is not None:
                self.activate_mesh(order, previous)
            else:
                current = next(o for o in self._orthogonal_sets if o.order == order)
                self._stashed[(order, tuple(current.sizes))] = (self._unhook(order), current)
                self._orthogonal_sets.remove(current)

    def _unhook(self, order: str) -> dict[str, _MeshInfo]:
        """Remove an order's entries from the active meshes without destroying them.

        Groups nobody fetched cost nothing to keep: PyTorch defers ncclCommInitRank to a
        group's first collective, so an untouched name is a Python object and no more.
        """
        removed = {}
        for name in self._mesh_names(order):
            info = self._meshes.pop(name, None)
            if info is not None:
                removed[name] = info
        return removed

    def _mesh_names(self, order: str) -> list[str]:
        """Every mesh name an order owns: each token subset."""
        tokens = order.split("-")
        return [
            "-".join(tokens[i] for i in subset)
            for r in range(1, len(tokens) + 1)
            for subset in itertools.combinations(range(len(tokens)), r)
        ]

    def _resolve_sizes(self, order: str, sizes: List[int]) -> List[int]:
        """Fill in a single ``-1`` from world_size, the same way create_parallel_group does."""
        sizes = list(sizes)
        if -1 not in sizes:
            return sizes
        fixed = 1
        for s in sizes:
            if s != -1:
                fixed *= s
        sizes[sizes.index(-1)] = dist.get_world_size() // fixed
        return sizes

    # -- Internal --

    def _validate_name(self, name: str) -> None:
        if name not in self._meshes:
            available = sorted(self._meshes.keys())
            # Check if it's a cross-orthogonal-set compound
            name_tokens = set(name.split("-"))
            for orth in self._orthogonal_sets:
                orth_tokens = set(orth.tokens)
                if name_tokens & orth_tokens and not name_tokens <= orth_tokens:
                    all_sets_tokens = [set(o.tokens) for o in self._orthogonal_sets]
                    raise ValueError(
                        f"'{name}' spans multiple orthogonal sets {all_sets_tokens}. " f"Cross-set compounds are not allowed."
                    )
            raise KeyError(f"Parallel group '{name}' not found. Available: {available}")


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

psm = ParallelStateManager.instance()
