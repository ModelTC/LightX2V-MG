# SPDX-License-Identifier: Apache-2.0
"""Two-family hybrid block offload inference built directly on LightX2V EventSlotWeightAsyncStreamManager + WeightModule."""

from __future__ import annotations

import os
import time

import torch
from loguru import logger

from lightx2v.models.networks.magi2.infer.transformer_infer import (
    Magi2PreviewTransformerInfer,
    Magi2RefinerTransformerInfer,
    Magi2TransformerInfer,
)
from lightx2v.models.networks.magi2.mindie_fused_mhmoe import begin_mhmoe_step
from lightx2v_platform.base.global_var import AI_DEVICE
from lightx2v_platform.ops.magi2.offload import EventSlotWeightAsyncStreamManager

torch_device_module = getattr(torch, AI_DEVICE)


class _SlotGraphs:
    """Capture compute only. Slot prefetch and its ready/free events stay on the host."""

    def __init__(self, streams, rope, ids, used, video_grid=None, sparse_blocks=None):
        self.state = torch.empty_like(streams)
        self.rope = torch.empty_like(rope)
        self.ids = ids
        self.used = used
        self.video_grid = video_grid
        self.sparse_blocks = sparse_blocks
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs = {}
        self.warmed = set()

    def run(self, infer, idx, slot, state):
        key = id(slot)
        if key not in self.warmed:
            self.warmed.add(key)
            return infer.run_block(idx, slot, state, self.rope, self.ids, self.used, self.video_grid, self.sparse_blocks)
        if state is not self.state:
            self.state.copy_(state)
        if key not in self.graphs:
            graph = torch.cuda.CUDAGraph()
            # Scratch is shared across serial replays. No graph output escapes the pool.
            with torch.cuda.graph(graph, pool=self.pool):
                self.state.copy_(infer.run_block(idx, slot, self.state, self.rope, self.ids, self.used, self.video_grid, self.sparse_blocks))
            self.graphs[key] = graph
        self.graphs[key].replay()
        return self.state


class _Magi2TwoFamilyOffloadMixin:
    """Schedules resident and offloaded MM/Main WeightModule blocks via LightX2V EventSlotWeightAsyncStreamManager."""

    def _init_offload_state(self, config: dict) -> None:
        self.offload_granularity = config.get("offload_granularity", "block")
        self._slot_graphs = None
        self.load_stream = None
        self.compute_stream = None
        self._family_managers: list[tuple[list[int], EventSlotWeightAsyncStreamManager]] = []
        self._block_to_family: dict[int, tuple[list[int], EventSlotWeightAsyncStreamManager]] = {}
        if self.offload_granularity == "block":
            self.infer_func = self.infer_with_blocks_offload

    def init_offload_managers(self, block_weights, device: torch.device) -> None:
        if self.offload_granularity != "block":
            return
        self.load_stream = torch_device_module.Stream(device=device)
        self.compute_stream = torch_device_module.default_stream(device=device)
        self._family_managers = []
        self._block_to_family = {}

        use_contiguous = bool(self.config.get("cpu_offload_block_contiguous", False))

        if block_weights.offload_mm_block_cuda_buffers is not None and block_weights.mm_offload_indices:
            mgr_mm = EventSlotWeightAsyncStreamManager("block", load_stream=self.load_stream, compute_stream=self.compute_stream)
            if use_contiguous:
                mgr_mm.init_contiguous_group(block_weights.offload_mm_group)
            else:
                mgr_mm.init_cuda_buffer(blocks_cuda_buffer=block_weights.offload_mm_block_cuda_buffers)
            entry = (list(block_weights.mm_offload_indices), mgr_mm)
            self._family_managers.append(entry)
            for idx in entry[0]:
                self._block_to_family[idx] = entry

        if block_weights.offload_main_block_cuda_buffers is not None and block_weights.main_offload_indices:
            mgr_main = EventSlotWeightAsyncStreamManager("block", load_stream=self.load_stream, compute_stream=self.compute_stream)
            if use_contiguous:
                mgr_main.init_contiguous_group(block_weights.offload_main_group)
            else:
                mgr_main.init_cuda_buffer(blocks_cuda_buffer=block_weights.offload_main_block_cuda_buffers)
            entry = (list(block_weights.main_offload_indices), mgr_main)
            self._family_managers.append(entry)
            for idx in entry[0]:
                self._block_to_family[idx] = entry

    def reset_offload_managers(self) -> None:
        if self.compute_stream is not None:
            self.compute_stream.synchronize()
        if self.load_stream is not None:
            self.load_stream.synchronize()
        for _, mgr in self._family_managers:
            mgr.reset_slots()

    def close(self) -> None:
        self.reset_offload_managers()
        for _, mgr in self._family_managers:
            if mgr.contiguous_transfer is not None:
                mgr.contiguous_transfer.close()
            elif hasattr(mgr, "close"):
                mgr.close()
        self._slot_graphs = None
        super().close()

    def _run_two_family_offload(self, block_weights, state: torch.Tensor, step_args: tuple) -> torch.Tensor:
        begin_mhmoe_step()
        blocks = block_weights.blocks
        resident = block_weights.resident_block_indices
        if not self._family_managers:
            for block_idx, block in enumerate(blocks):
                state = self.run_block(block_idx, block, state, *step_args)
            return state

        caller = torch_device_module.current_stream(self.load_stream.device)
        self.load_stream.wait_stream(caller)

        def _prefetch(mgr: EventSlotWeightAsyncStreamManager, slot_idx: int, pos: int, indices: list[int]) -> None:
            if mgr.contiguous_transfer is not None:
                mgr.prefetch_to_slot(slot_idx, pos, mgr.contiguous_group.blocks)
            else:
                mgr.prefetch_to_slot(slot_idx, indices[pos], blocks)

        assigned: dict[int, tuple[list[int], EventSlotWeightAsyncStreamManager, int]] = {}
        cursors: dict[int, int] = {}
        t_loop0 = time.perf_counter()
        t_prefetch = 0.0
        t_wait_call = 0.0
        t_run = 0.0
        t_wait_sync = 0.0
        n_prefetch = 2 * len(self._family_managers)
        wait_pairs = []
        _prof_on = os.environ.get("MAGI2_STAGE_TIMER", "0") == "1"
        for indices, mgr in self._family_managers:
            count = min(2, len(indices))
            for slot_idx in range(count):
                b_idx = indices[slot_idx]
                _t = time.perf_counter()
                _prefetch(mgr, slot_idx, slot_idx, indices)
                t_prefetch += time.perf_counter() - _t
                assigned[b_idx] = (indices, mgr, slot_idx)
            cursors[id(mgr)] = count

        try:
            for block_idx in range(len(blocks)):
                if block_idx in resident:
                    state = self.run_block(block_idx, blocks[block_idx], state, *step_args)
                    continue
                indices, mgr, slot_idx = assigned.pop(block_idx)
                _ev0 = None
                if _prof_on:
                    try:
                        _ev0 = torch.npu.Event(enable_timing=True)
                        _ev0.record(self.compute_stream)
                    except Exception:
                        _ev0 = None
                _t = time.perf_counter()
                slot = mgr.wait_ready(slot_idx, stream=self.compute_stream)
                t_wait_call += time.perf_counter() - _t
                if _ev0 is not None:
                    try:
                        _ev1 = torch.npu.Event(enable_timing=True)
                        _ev1.record(self.compute_stream)
                        wait_pairs.append((_ev0, _ev1))
                    except Exception:
                        pass
                _t = time.perf_counter()
                if self._slot_graphs is None:
                    state = self.run_block(block_idx, slot, state, *step_args)
                else:
                    state = self._slot_graphs.run(self, block_idx, slot, state)
                t_run += time.perf_counter() - _t
                mgr.record_free(slot_idx, stream=self.compute_stream)
                next_pos = cursors[id(mgr)]
                if next_pos < len(indices):
                    next_idx = indices[next_pos]
                    cursors[id(mgr)] = next_pos + 1
                    _t = time.perf_counter()
                    _prefetch(mgr, slot_idx, next_pos, indices)
                    t_prefetch += time.perf_counter() - _t
                    n_prefetch += 1
                    assigned[next_idx] = (indices, mgr, slot_idx)
            t_loop = time.perf_counter() - t_loop0
            wait_ev_stream_ms = -1.0
            if wait_pairs:
                try:
                    self.compute_stream.synchronize()
                    wait_ev_stream_ms = sum(float(a.elapsed_time(b)) for a, b in wait_pairs)
                except Exception:
                    wait_ev_stream_ms = -2.0
            try:
                from lightx2v.utils.parallel import is_main_process

                if is_main_process():
                    logger.info(
                        "[offload-host] prefetch={:.3f}s wait_call={:.3f}s run_enqueue={:.3f}s loop={:.3f}s n_prefetch={} n_wait={} wait_stream_sum={:.3f}ms",
                        t_prefetch,
                        t_wait_call,
                        t_run,
                        t_loop,
                        n_prefetch,
                        len(wait_pairs),
                        wait_ev_stream_ms,
                    )
            except Exception:
                pass
            return state
        finally:
            self.reset_offload_managers()


class Magi2OffloadTransformerInfer(_Magi2TwoFamilyOffloadMixin, Magi2TransformerInfer):
    """Official MAGI-2 hybrid block offload transformer infer."""

    def __init__(self, config: dict, arch, *, sp_group=None, ep_group=None) -> None:
        super().__init__(config, arch, sp_group=sp_group, ep_group=ep_group)
        self._init_offload_state(config)

    @torch.no_grad()
    def infer_with_blocks_offload(self, block_weights, pre_infer_out) -> torch.Tensor:
        if self.config.get("magi2_slot_graph"):
            streams, rope, ids, used = pre_infer_out.streams, pre_infer_out.rope, pre_infer_out.modality_ids, pre_infer_out.used_tokens
            video_grid = pre_infer_out.video_grid
            chunk = self.config.get("token_chunk_size")
            if chunk and len(streams) > chunk:
                raise ValueError("magi2_slot_graph requires token_chunk_size >= local token count or disabled chunking")
            # A new sequence can change the modality runs even with identical shapes.
            graphs = self._slot_graphs
            if graphs is None or graphs.ids is not ids or graphs.used != used or graphs.video_grid != video_grid or graphs.sparse_blocks is not pre_infer_out.sparse_blocks:
                self._slot_graphs = _SlotGraphs(streams, rope, ids, used, video_grid, pre_infer_out.sparse_blocks)
            self._slot_graphs.rope.copy_(rope)
        return self._run_two_family_offload(block_weights, pre_infer_out.streams, self._block_args(pre_infer_out))


class Magi2PreviewOffloadTransformerInfer(_Magi2TwoFamilyOffloadMixin, Magi2PreviewTransformerInfer):
    """Legacy MAGI-2-preview Stage 1 hybrid block offload transformer infer."""

    def __init__(self, config: dict, arch, *, sp_group=None, ep_group=None) -> None:
        super().__init__(config, arch, sp_group=sp_group, ep_group=ep_group)
        self._init_offload_state(config)

    @torch.no_grad()
    def infer_with_blocks_offload(self, block_weights, pre_infer_out) -> torch.Tensor:
        return self._run_two_family_offload(
            block_weights,
            pre_infer_out.streams,
            (pre_infer_out.rope, pre_infer_out.modality_ids, pre_infer_out.used_tokens),
        )


class Magi2RefinerOffloadTransformerInfer(_Magi2TwoFamilyOffloadMixin, Magi2RefinerTransformerInfer):
    """Legacy MAGI-2-preview Stage 2 Refiner hybrid block offload transformer infer."""

    def __init__(self, config: dict, arch, *, sp_group=None) -> None:
        super().__init__(config, arch, sp_group=sp_group)
        self._init_offload_state(config)

    @torch.no_grad()
    def infer_with_blocks_offload(self, block_weights, pre_infer_out) -> torch.Tensor:
        return self._run_two_family_offload(
            block_weights,
            pre_infer_out.rows,
            (pre_infer_out.rope, pre_infer_out.modality_ids, pre_infer_out.q_ranges, pre_infer_out.k_ranges),
        )
