# Copyright (c) 2026 SandAI. All Rights Reserved.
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

"""Generic SimpleFSDP (torchtitan) parameter sharding for inference.

Shards params as ``Shard(0)`` DTensors via ``data_parallel(mode="fully_shard")``.
Model-specific behavior comes from :class:`SimpleFSDPModelSpec`.

* :func:`shard_simplefsdp_model` — experts then dense, fix uneven shards,
  materialize local 1/N, wrap forward / device moves.
* :func:`load_simplefsdp_weights` — SKIP_LOAD init or DCP load, then rebuild
  leftover meta tensors via ``reset_parameters()``.
"""

from __future__ import annotations

import os
import contextlib

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed._functional_collectives import AsyncCollectiveTensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.nn.modules.module import _IncompatibleKeys
from torchtitan.experiments.simple_fsdp.simple_fsdp import (
    MixedPrecisionPolicy,
    ReplicateComputation,
    data_parallel,
    disable_active_parametrization,
)

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.config import EngineConfig
from lightx2v.models.networks.magi2_s5000.distributed.parallel_state import group_for_ranks, name_process_group
from lightx2v.models.networks.magi2_s5000.common import print_rank_0

from .offload import disable_device_movement
from .spec import SPEC_ATTR, SimpleFSDPModelSpec, get_simplefsdp_spec
from lightx2v.models.networks.magi2_s5000.common.section_timer import section

# Per dense_fsdp_size: models of one process (Base and the MoE SR) may shard their dense weights differently.
_DENSE_FSDP_GROUPS: "dict[int, dist.ProcessGroup]" = {}


def _waited(t: torch.Tensor) -> torch.Tensor:
    if isinstance(t, AsyncCollectiveTensor):
        return t.wait()
    if isinstance(t, DTensor) and isinstance(t._local_tensor, AsyncCollectiveTensor):
        return DTensor.from_local(t._local_tensor.wait(), t.device_mesh, t.placements, run_check=False)
    return t


_replicate_compute = ReplicateComputation.replicate_compute


def _replicate_compute_waited(self: ReplicateComputation, x: DTensor) -> torch.Tensor:
    """A gathered parameter as a plain tensor whose all-gather is waited for.

    Eager funcol hands back an ``AsyncCollectiveTensor``, which waits only when an aten op touches it. The MATE and
    Triton kernels take raw pointers instead (the MoE router's gate, the FP8 scales, the indexer projections), so
    they would read the gather's output before it lands."""
    with section("fsdp.gather"):
        kept = _persistent.get(id(x))
        if kept is not None:
            return kept
        gathered = _ready.pop(id(x), None)
        if gathered is None:
            gathered = _prefetched.pop(id(x), None)
        if gathered is None:
            gathered = _replicate_compute(self, x)
        gathered = _waited(gathered)
        if id(x) in _persistent_ids:
            _persistent[id(x)] = gathered
        return gathered


ReplicateComputation.replicate_compute = _replicate_compute_waited

# MAGI2_FSDP_PREFETCH=1: the layer loop issues the next layer's all-gathers before running the current one, so the
# gathers overlap the current layer's compute instead of each blocking its first use (one extra layer of gathered
# dense weights, about 1.3 GB a rank for the base).
FSDP_PREFETCH = os.environ.get("MAGI2_FSDP_PREFETCH", "0") == "1"
# Sharded parameter (by id) -> its issued, not yet waited all-gather.
_prefetched: dict = {}


def _fsdp_params(module: "nn.Module"):
    """(ReplicateComputation, sharded parameter) of every SimpleFSDP parameter under *module*. torchtitan does not use
    torch's parametrize: it swaps each module's class for a ``SimpleFSDP<Cls>`` subclass whose parameter properties
    call the ReplicateComputation held in the property getter's closure on ``self._parameters[name]``. The offload
    setup subclasses every module class once more (``_with_pass_through_apply``), so the property is looked up along
    the MRO rather than on the module's own class."""
    for m in module.modules():
        mro = type(m).__mro__
        for name, param in m._parameters.items():
            prop = next((k.__dict__[name] for k in mro if name in k.__dict__), None)
            closure = getattr(getattr(prop, "fget", None), "__closure__", None) or ()
            for cell in closure:
                if isinstance(cell.cell_contents, ReplicateComputation):
                    yield cell.cell_contents, param
                    break


def prefetch_gathers(module: "nn.Module") -> None:
    """Issue, without waiting, the all-gathers of every SimpleFSDP parameter under *module*; their next access takes
    them (``_replicate_compute_waited``). Collective order is the same on every rank: modules() order."""
    if not FSDP_PREFETCH or FSDP_COALESCE:
        return
    for rc, param in _fsdp_params(module):
        if rc.mode in ("fully_shard", "hybrid_shard") and id(param) not in _prefetched and id(param) not in _persistent:
            _prefetched[id(param)] = _replicate_compute(rc, param)


def drop_prefetched() -> None:
    _prefetched.clear()


# MAGI2_FSDP_COALESCE=1: a layer's sharded parameters arrive with one all-gather of their bytes, cut back into the
# full tensors, instead of one DTensor redistribute each (about 56 a layer, every one a small latency-bound
# collective behind DTensor's Python dispatch). The bytes are the same, so the weights are the same bit for bit.
# Takes precedence over MAGI2_FSDP_PREFETCH (S5000 runs collectives and compute one after the other anyway).
FSDP_COALESCE = os.environ.get("MAGI2_FSDP_COALESCE", "0") == "1"
# Sharded parameter (by id) -> its full tensor from gather_coalesced(), taken by the parameter's next access.
_ready: dict = {}


def gather_coalesced(module: "nn.Module") -> None:
    """Gather every sharded SimpleFSDP parameter under *module* that is not kept already, one all-gather per mesh.
    Parameters other than an even Shard(0) on a 1-D mesh are left to the per-parameter path."""
    if not FSDP_COALESCE:
        return
    by_mesh: dict = {}
    for rc, param in _fsdp_params(module):
        if rc.mode not in ("fully_shard", "hybrid_shard") or id(param) in _persistent or id(param) in _ready:
            continue
        if not isinstance(param, DTensor) or param.device_mesh.ndim != 1 or rc.device_mesh.ndim != 1:
            continue
        if tuple(param.placements) != (Shard(0),) or param.shape[0] % rc.device_mesh.size():
            continue
        by_mesh.setdefault(id(rc.device_mesh), (rc.device_mesh, []))[1].append(param)
    with section("fsdp.gather_coalesced"):
        for mesh, params in by_mesh.values():
            group, n = mesh.get_group(), mesh.size()
            shards = [p.to_local() for p in params]
            flat = torch.cat([s.contiguous().view(-1).view(torch.uint8) for s in shards])
            out = torch.empty(n * flat.numel(), dtype=torch.uint8, device=flat.device)
            dist.all_gather_into_tensor(out, flat, group=group)
            out = out.view(n, -1)
            offset = 0
            for p, s in zip(params, shards):
                size = s.numel() * s.element_size()
                # Rank r's bytes of p are rows [r * s.shape[0], (r + 1) * s.shape[0]) of the full tensor.
                _ready[id(p)] = out[:, offset : offset + size].contiguous().view(s.dtype).view(s.shape[0] * n, *s.shape[1:])
                offset += size


def drop_ready() -> None:
    """Forget coalesced gathers no access took (a parameter a layer did not use this step)."""
    _ready.clear()


# MAGI2_FSDP_CACHE_LAYERS=K: the first K layers keep their gathered dense weights from the first step of a denoise to
# its end (inference weights do not change between steps), so only the other layers all-gather every step. Costs K
# layers of full dense weights on every rank; released by drop_persistent() when the denoise ends.
_persistent_ids: set = set()
_persistent: dict = {}
# Bumped by drop_persistent(), so a layer stack sees each denoise's first forward.
_denoise_epoch = [0]


def keep_gathered(module: "nn.Module") -> int:
    """Mark *module*'s sharded SimpleFSDP parameters to keep their gathered tensors until drop_persistent()."""
    n = 0
    for rc, param in _fsdp_params(module):
        if rc.mode in ("fully_shard", "hybrid_shard"):
            _persistent_ids.add(id(param))
            n += 1
    return n


def gathered_bytes(module: "nn.Module") -> int:
    """Bytes the gathered (full) sharded SimpleFSDP parameters of *module* take on a rank."""
    return sum(
        param.numel() * param.element_size() for rc, param in _fsdp_params(module) if rc.mode in ("fully_shard", "hybrid_shard")
    )


def unkeep_all() -> None:
    """Forget every keep_gathered() mark (and the tensors kept for them)."""
    _persistent.clear()
    _persistent_ids.clear()


def denoise_epoch() -> int:
    return _denoise_epoch[0]


def drop_persistent() -> None:
    _persistent.clear()
    _denoise_epoch[0] += 1


def _build_dense_fsdp_group(dense_fsdp_size: int, world: int) -> "dist.ProcessGroup":
    """THIS rank's dense-FSDP group: contiguous block of ``dense_fsdp_size``.

    ``dense_fsdp_size == world`` -> ``WORLD``. Else partition into ``[0:k),
    [k:2k), ...``; ``new_group`` is collective so every rank builds every block
    in order. Cached per process and size.
    """
    if dense_fsdp_size == world:
        return dist.group.WORLD
    if dense_fsdp_size in _DENSE_FSDP_GROUPS:
        return _DENSE_FSDP_GROUPS[dense_fsdp_size]
    my_rank = dist.get_rank()
    for base in range(0, world, dense_fsdp_size):
        ranks = list(range(base, base + dense_fsdp_size))
        group = group_for_ranks(ranks, f"dense_fsdp/{'_'.join(map(str, ranks))}")
        if my_rank in ranks:
            _DENSE_FSDP_GROUPS[dense_fsdp_size] = group
    return _DENSE_FSDP_GROUPS[dense_fsdp_size]


@contextlib.contextmanager
def _allow_integer_params():
    """Let ``data_parallel`` re-wrap integer parameters.

    It rebuilds every param as ``nn.Parameter(sharded)``, taking the default
    ``requires_grad=True`` that integer dtypes reject. W4A8 inference keeps its
    packed int4 codes in int8 params so they shard like the bf16 weights they
    replace, so clear the flag rather than leave those tensors unsharded.
    """
    original_new = nn.Parameter.__new__

    def new_without_grad_for_ints(cls, data=None, requires_grad=True):
        if isinstance(data, torch.Tensor) and not (data.is_floating_point() or data.is_complex()):
            requires_grad = False
        return original_new(cls, data, requires_grad)

    nn.Parameter.__new__ = new_without_grad_for_ints
    try:
        yield
    finally:
        nn.Parameter.__new__ = original_new


def _replicate_uneven_shard_params(model: nn.Module) -> int:
    """Replicate ``Shard(0)`` params whose dim0 is not divisible by their mesh size."""
    n = 0
    for mod in model.modules():
        for p_name, p in dict(mod.named_parameters(recurse=False)).items():
            if not isinstance(p, DTensor):
                continue
            placements = p._spec.placements
            if not any(getattr(pl, "is_shard", lambda: False)() for pl in placements):
                continue
            mesh = p._spec.mesh
            mesh_size = mesh.size()
            if mesh_size <= 1 or p.shape[0] % mesh_size == 0:
                continue
            replicated = p.redistribute(device_mesh=mesh, placements=[Replicate()] * mesh.ndim)
            mod.register_parameter(p_name, nn.Parameter(replicated, requires_grad=p.requires_grad))
            n += 1
    return n


def _materialize_local_shards(model: nn.Module, device: torch.device, keep_meta_keys: frozenset[str]) -> int:
    """``to_empty`` local shards; restore real-device buffers; leave ``keep_meta_keys`` on meta.

    Buffers built with explicit ``device=`` survive the meta build and must be
    put back after ``to_empty``. ``rebuildable_keys`` stay on meta so a missed
    rebuild fails loudly. Returns count of preserved buffers.
    """
    preserved: list[tuple[nn.Module, str, torch.Tensor]] = []
    kept_meta: list[tuple[nn.Module, str, torch.Tensor]] = []
    for mod_name, mod in model.named_modules():
        for buf_name, buf in mod.named_buffers(recurse=False):
            if not buf.is_meta:
                preserved.append((mod, buf_name, buf))
            elif (f"{mod_name}.{buf_name}" if mod_name else buf_name) in keep_meta_keys:
                kept_meta.append((mod, buf_name, buf))

    model.to_empty(device=device)

    # Same as Module._apply; register_buffer would reject an already-taken name.
    for mod, buf_name, buf in preserved:
        mod._buffers[buf_name] = buf.to(device)
    for mod, buf_name, buf in kept_meta:
        mod._buffers[buf_name] = buf
    return len(preserved)


def _meta_tensor_names(mod: nn.Module) -> list[str]:
    """Own meta buffers plus plain tensor attrs (e.g. wan rope tables, not buffers)."""
    names = [name for name, buf in mod.named_buffers(recurse=False) if buf.is_meta]
    names += [name for name, value in vars(mod).items() if isinstance(value, torch.Tensor) and value.is_meta]
    return names


def _rebuild_meta_tensors(model: nn.Module, device: torch.device, log_prefix: str) -> int:
    """Call ``reset_parameters()`` on modules that still own meta tensors.

    Used after both load paths. Modules that also own parameters are refused so
    loaded weights are not overwritten.
    """
    n = 0
    for mod_name, mod in model.named_modules():
        meta_names = _meta_tensor_names(mod)
        if not meta_names:
            continue
        qualified = [f"{mod_name}.{name}" if mod_name else name for name in meta_names]
        if not hasattr(mod, "reset_parameters"):
            raise RuntimeError(
                f"{log_prefix}: {qualified} are still on meta and {type(mod).__name__} has no "
                "reset_parameters(). Give the module a reset_parameters() that recomputes them, "
                "or construct them with an explicit device= so the meta build keeps their values."
            )
        if any(True for _ in mod.parameters(recurse=False)) or hasattr(mod, "parametrizations"):
            raise RuntimeError(
                f"{log_prefix}: {qualified} are still on meta but {type(mod).__name__} also owns "
                "parameters, so calling its reset_parameters() would overwrite loaded weights. "
                "Move the computed tensors into a parameter-free submodule."
            )
        for name in meta_names:
            if name in mod._buffers:
                mod._buffers[name] = torch.empty_like(mod._buffers[name], device=device)
        with torch.device(device), disable_active_parametrization():
            mod.reset_parameters()
        if _meta_tensor_names(mod):
            raise RuntimeError(
                f"{log_prefix}: {type(mod).__name__}.reset_parameters() left "
                f"{_meta_tensor_names(mod)} on meta; it must recompute them on the current device."
            )
        n += len(meta_names)
        print_rank_0(f"{log_prefix}: recomputed {qualified} (no checkpoint carries them)")
    return n


def _run_load_state_dict_post_hooks(model: nn.Module, log_prefix: str) -> int:
    """Fire the ``load_state_dict`` post-hooks that both load paths bypass.

    Modules use those hooks to rebuild non-persistent state derived from loaded
    parameters (e.g. the row-wise fp8 weight scale that
    ``Fp8GroupedLinear`` caches for dynamic-token inference). DCP
    writes into the DTensor shards in place and the SKIP_LOAD path initializes
    them directly, so neither calls ``nn.Module.load_state_dict`` and the
    derived state would keep its uninitialized ``to_empty`` contents.

    Key validation already happened in the loader, hence the empty
    ``incompatible_keys``. ``_load_state_dict_post_hooks`` is the only way to
    reach the hooks ``register_load_state_dict_post_hook`` stores.
    """
    incompatible_keys = _IncompatibleKeys([], [])
    n = 0
    for module in model.modules():
        for hook in list(module._load_state_dict_post_hooks.values()):
            hook(module, incompatible_keys)
            n += 1
    if n:
        print_rank_0(f"{log_prefix}: ran {n} load_state_dict post-hook(s) to rebuild derived state")
    return n


def _dp_mode(mesh: DeviceMesh) -> str:
    """``fully_shard`` all-gathers every forward even on a 1-rank mesh, which NCCL serves as a full
    DtoD copy; ``replicate`` there keeps the same local tensor and issues no collective."""
    return "fully_shard" if mesh.size() > 1 else "replicate"


def _wrap_forward_for_simplefsdp(model: nn.Module) -> None:
    """Run forward under ``no_grad`` outside ``inference_mode``.

    SimpleFSDP all-gather hits an autograd path that has no sharding strategy
    under ``inference_mode``; eval often wraps sampling in it, so exit locally.
    """
    original_forward = model.forward

    def forward(*args, **kwargs):
        if getattr(model, "_sfsdp_offloaded", False):
            model.to(device=PLATFORM.device())
        with torch.inference_mode(False), torch.no_grad():
            return original_forward(*args, **kwargs)

    model.forward = forward


def shard_simplefsdp_model(spec: SimpleFSDPModelSpec, model: nn.Module, engine_config: EngineConfig) -> nn.Module:
    """Shard a meta-built model per ``spec``; weights stay uninitialized until load.

    Experts first (on expert mesh), then dense; uneven dim0 -> Replicate; then
    materialize local shards and stash ``spec`` for the loader.
    """
    from lightx2v.models.networks.magi2_s5000.distributed import psm

    world = psm.get_world_size()

    dense_fsdp_size = int(engine_config.dense_fsdp_size) or world
    if world % dense_fsdp_size != 0:
        raise ValueError(f"SimpleFSDP: world_size ({world}) must be divisible by dense_fsdp_size ({dense_fsdp_size}).")

    dense_group = _build_dense_fsdp_group(dense_fsdp_size, world)
    dense_mesh = DeviceMesh.from_group(dense_group, PLATFORM.device_type, mesh_dim_names=("fsdp",))
    summary = f" | {spec.layout_summary()}" if spec.layout_summary is not None else ""
    print_rank_0(f"SimpleFSDP[{spec.name}]: dense fsdp={dense_fsdp_size} | cp={psm.get_world_size('cp')}{summary}")

    # param_dtype=None: gather in each param's stored dtype (bf16/fp32/fp8).
    mp = MixedPrecisionPolicy(param_dtype=None)

    n_expert_mods = 0
    with _allow_integer_params():
        if spec.expert_modules is not None:
            if spec.expert_mesh is None:
                raise ValueError(f"SimpleFSDP[{spec.name}]: spec.expert_modules is set but spec.expert_mesh is not.")
            expert_mesh = spec.expert_mesh()
            # MAGI2_EXPERT_FSDP=0 keeps each EP shard whole on every edp rank (replicate, no gather). With CP over two
            # nodes the edp ranks sit on different nodes, so sharded experts were all-gathered across the nodes in
            # every layer of every step; the online deployment runs EXPERT_FSDP 1 as well.
            expert_mode = "replicate" if os.environ.get("MAGI2_EXPERT_FSDP", "1") == "0" else _dp_mode(expert_mesh)
            for m in spec.expert_modules(model):
                data_parallel(m, expert_mesh, mode=expert_mode, ac_mode="full", mp_policy=mp)
                n_expert_mods += 1
        model = data_parallel(model, dense_mesh, mode=_dp_mode(dense_mesh), ac_mode="full", mp_policy=mp)
    print_rank_0(f"SimpleFSDP[{spec.name}]: {n_expert_mods} expert module(s) on expert mesh (mode {expert_mode if spec.expert_modules is not None else '-'}), rest on dense mesh")

    # Uneven Shard(0) pads only trailing ranks -> per-rank graph divergence -> NCCL deadlock.
    n_repl = _replicate_uneven_shard_params(model)
    if n_repl:
        print_rank_0(
            f"SimpleFSDP[{spec.name}]: replicated {n_repl} param(s) with dim0 % (own mesh size) != 0 "
            f"(uneven Shard(0) -> per-rank graph divergence); kept the rest Shard(0)"
        )

    n_kept = _materialize_local_shards(model, PLATFORM.device(), spec.rebuildable_keys)
    if n_kept:
        print_rank_0(f"SimpleFSDP[{spec.name}]: kept {n_kept} already-computed buffer(s) through materialization")

    n_dtensor = sum(isinstance(p, DTensor) for p in model.parameters())
    n_total = sum(1 for _ in model.parameters())
    local_numel = sum((p.to_local() if isinstance(p, DTensor) else p).numel() for p in model.parameters())
    print_rank_0(
        f"SimpleFSDP[{spec.name}]: sharded params {n_dtensor}/{n_total} as DTensor, "
        f"local shard params={local_numel / 1e9:.2f}B (dense fsdp={dense_fsdp_size})"
    )

    setattr(model, SPEC_ATTR, spec)
    _wrap_forward_for_simplefsdp(model)
    disable_device_movement(model)
    return model


def load_simplefsdp_weights(model: nn.Module, engine_config: EngineConfig) -> nn.Module:
    """Fill the local shards from ``spec.storage_reader``, then rebuild the derived state
    (:func:`_rebuild_meta_tensors`, :func:`_run_load_state_dict_post_hooks`)."""
    spec = get_simplefsdp_spec(model)
    if spec is None:
        raise ValueError("load_simplefsdp_weights called on a model that was not sharded by shard_simplefsdp_model")

    from .dcp_loader import load_sharded_state_dict_dcp

    reader = spec.storage_reader(model, engine_config)
    load_sharded_state_dict_dcp(
        model, reader, rebuildable_keys=spec.rebuildable_keys, log_prefix=f"SimpleFSDP[{spec.name}] load"
    )

    _rebuild_meta_tensors(model, PLATFORM.device(), f"SimpleFSDP[{spec.name}]")
    _run_load_state_dict_post_hooks(model, f"SimpleFSDP[{spec.name}]")

    meta_params = [name for name, p in model.named_parameters() if (p.to_local() if isinstance(p, DTensor) else p).is_meta]
    assert not meta_params, (
        f"SimpleFSDP[{spec.name}]: {len(meta_params)} parameters still on meta device after "
        f"materialization + init, e.g. {meta_params[:8]}"
    )
    print_rank_0(f"SimpleFSDP[{spec.name}]: local shards initialized")
    return model
