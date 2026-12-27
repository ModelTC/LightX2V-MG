# SPDX-License-Identifier: Apache-2.0
"""Rank-0 Qwen3.5-27B text encoder for MAGI-2 with CJK pre-tokenization and async block streaming."""

from __future__ import annotations

import gc
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist
from loguru import logger
from transformers import AutoTokenizer
from transformers.models.qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel
from transformers.models.qwen3_5.modeling_qwen3_5 import create_causal_mask, create_recurrent_attention_mask

from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager, record_stream
from lightx2v.common.offload.module_adapter import NativeModuleBlockSlot, NativeModuleBlockSource
from lightx2v.common.offload.safetensors_prefetch import staged_files
from lightx2v.models.networks.magi2.checkpoint_io import read_weight_map
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)

FIGURE_ONE = "<Figure 1>"
_REFERENCE_HINT = f"The first frame refers to {FIGURE_ONE}"
_CJK_PATTERN = "([\u1100-\u11ff\u2e80-\ua4cf\ua840-\ud7af\uf900-\ufaff\ufe30-\ufe4f\uff65-\uffdc\U00020000-\U0002ffff])"


def _isolate_cjk_characters(tokenizer) -> None:
    from tokenizers import Regex, pre_tokenizers

    backend = tokenizer.backend_tokenizer
    if getattr(backend, "_magi2_cjk_isolated", False):
        return
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(_CJK_PATTERN), behavior="isolated"),
            backend.pre_tokenizer,
        ]
    )
    backend._magi2_cjk_isolated = True


def ensure_figure_phrase(prompt: str) -> str:
    """Attach the `<Figure 1>` reference phrase before tokenization when conditioning on an image."""
    if FIGURE_ONE in prompt:
        return prompt
    try:
        parsed = json.loads(prompt)
        if not isinstance(parsed, dict):
            raise ValueError("prompt JSON is not an object")
    except (json.JSONDecodeError, TypeError, ValueError):
        return prompt + f"reference_layer:{_REFERENCE_HINT}"
    parsed["reference_layer"] = [_REFERENCE_HINT]
    return json.dumps(parsed, ensure_ascii=False)


def pool_figure_embedding(
    *,
    prompt: str,
    tokenizer,
    prompt_embeds: torch.Tensor,
    phrase: str = FIGURE_ONE,
    offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pool embeddings for the part of a figure marker retained by the tokenizer."""
    start = prompt.find(phrase)
    if start >= 0:
        if offsets is None:
            offsets = tokenizer([prompt], return_tensors="pt", return_offsets_mapping=True, truncation=False)["offset_mapping"][0]
        begin, end = offsets[: len(prompt_embeds)].unbind(-1)
        rows = ((begin < start + len(phrase)) & (end > start) & (begin < end)).nonzero().flatten()
        if rows.numel():
            return prompt_embeds.index_select(0, rows.to(prompt_embeds.device)).mean(dim=0)
    return prompt_embeds.new_zeros(prompt_embeds.shape[-1])


def load_qwen_state(model, weight_map, map_key, load_workers, *, direct_io_workers=0):
    required_keys = model.state_dict().keys()
    by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for src_key, path in weight_map.items():
        dst_key = map_key(src_key)
        if dst_key not in required_keys:
            continue
        by_shard[path].append((src_key, dst_key))

    def read_shard(item: tuple[str, list[tuple[str, str]]]) -> dict[str, torch.Tensor]:
        path, entries = item
        out: dict[str, torch.Tensor] = {}
        readers = min(4, direct_io_workers)
        with staged_files([path], readers=readers) as open_file, open_file(path, framework="pt") as handle:
            for src, dst in entries:
                out[dst] = handle.get_tensor(src)
        return out

    state: dict[str, torch.Tensor] = {}
    with ThreadPoolExecutor(max_workers=load_workers) as pool:
        for chunk in pool.map(read_shard, by_shard.items()):
            state.update(chunk)

    missing = sorted(required_keys - state.keys())
    if missing:
        raise ValueError(f"Qwen3.5 missing {len(missing)} parameter(s), first: {missing[:8]}")

    return state


def _map_text_key(raw_key: str) -> str | None:
    name = raw_key
    if name.startswith("model."):
        name = name[len("model.") :]
    if name.startswith(("visual.", "mtp.", "lm_head.")):
        return None
    if name.startswith("language_model."):
        name = name[len("language_model.") :]
    return name


class Qwen35EncoderBase:
    """Rank-zero Qwen execution shared by the text-only and multimodal encoders."""

    def __init__(self, checkpoint_dir, device, param_dtype, cpu_offload):
        self.checkpoint_dir = checkpoint_dir
        self.device = device
        self.param_dtype = param_dtype
        self.cpu_offload = bool(cpu_offload)
        self.is_distributed = dist.is_initialized() and dist.get_world_size() > 1
        self.is_src_rank = (not dist.is_initialized()) or dist.get_rank() == 0

    def _run_active_layers(self, lm, embeds, attention_mask, position_ids=None):
        if position_ids is None:
            position_ids = torch.arange(embeds.shape[1], device=embeds.device).view(1, 1, -1).expand(4, embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            mrope_position_ids = position_ids[1:]
        else:
            text_position_ids = None
            mrope_position_ids = position_ids

        mask_kwargs = {
            "config": lm.config,
            "inputs_embeds": embeds,
            "attention_mask": attention_mask,
            "past_key_values": None,
            "position_ids": text_position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        lm.rotary_emb = lm.rotary_emb.to(self.device)
        position_embeddings = lm.rotary_emb(embeds, mrope_position_ids)

        if self.cpu_offload:
            return self._run_active_layers_streamed(lm, embeds, position_embeddings, causal_mask_mapping, text_position_ids)
        hidden_states = embeds
        layer_types = lm.config.layer_types
        for idx, decoder_layer in enumerate(lm.layers):
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_mapping[layer_types[idx]],
                position_ids=text_position_ids,
                past_key_values=None,
                use_cache=False,
            )

        return hidden_states

    def _run_active_layers_streamed(
        self,
        lm,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        causal_mask_mapping: dict[str, torch.Tensor | None],
        text_position_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        layers = lm.layers
        layer_types = lm.config.layer_types
        num_layers = len(layers)

        load_stream = torch_device_module.Stream(device=self.device)
        compute_stream = torch_device_module.Stream(device=self.device)
        caller = torch_device_module.current_stream()
        compute_stream.wait_stream(caller)
        load_stream.wait_stream(caller)
        for t in (hidden_states, position_embeddings, text_position_ids, *causal_mask_mapping.values()):
            record_stream(t, compute_stream)

        pools: dict[str, dict] = {}
        for idx, ltype in enumerate(layer_types):
            if ltype not in pools:
                slots = [NativeModuleBlockSlot(layers[idx], self.device) for _ in range(2)]
                mgr = EventSlotWeightAsyncStreamManager("block", load_stream=load_stream, compute_stream=compute_stream)
                mgr.init_cuda_buffer(blocks_cuda_buffer=slots)
                pools[ltype] = {
                    "indices": [],
                    "sources": {},
                    "manager": mgr,
                    "cursor": 0,
                }
            pools[ltype]["indices"].append(idx)
            pools[ltype]["sources"][idx] = NativeModuleBlockSource(layers[idx])

        assigned: dict[int, tuple[dict, int]] = {}
        for pool in pools.values():
            count = min(2, len(pool["indices"]))
            for slot_idx in range(count):
                b_idx = pool["indices"][slot_idx]
                pool["manager"].prefetch_to_slot(slot_idx, b_idx, pool["sources"])
                assigned[b_idx] = (pool, slot_idx)
            pool["cursor"] = count

        try:
            with torch_device_module.stream(compute_stream):
                for b_idx in range(num_layers):
                    pool, slot_idx = assigned.pop(b_idx)
                    slot = pool["manager"].wait_ready(slot_idx, stream=compute_stream)
                    hidden_states = slot.module(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=causal_mask_mapping[layer_types[b_idx]],
                        position_ids=text_position_ids,
                        past_key_values=None,
                        use_cache=False,
                    )
                    pool["manager"].record_free(slot_idx, stream=compute_stream)
                    next_pos = pool["cursor"]
                    if next_pos < len(pool["indices"]):
                        next_idx = pool["indices"][next_pos]
                        pool["cursor"] = next_pos + 1
                        pool["manager"].prefetch_to_slot(slot_idx, next_idx, pool["sources"])
                        assigned[next_idx] = (pool, slot_idx)
            caller.wait_stream(compute_stream)
            record_stream(hidden_states, caller)
            return hidden_states
        finally:
            compute_stream.synchronize()
            load_stream.synchronize()
            for pool in pools.values():
                pool["manager"].reset_slots()
            del pools

    def _broadcast_tensor(self, tensor: torch.Tensor | None, *, error: Exception | None = None) -> torch.Tensor:
        if not self.is_distributed:
            if error is not None:
                raise error
            assert tensor is not None
            return tensor.to(self.device)
        if self.is_src_rank:
            if error is not None:
                meta = [f"{type(error).__name__}: {error}", None, None]
            else:
                assert tensor is not None
                meta = [None, tuple(tensor.shape), tensor.dtype]
        else:
            meta = [None, None, None]
        dist.broadcast_object_list(meta, src=0)
        err_msg, shape, dtype = meta
        if err_msg is not None:
            if error is not None:
                raise error
            raise RuntimeError(f"Rank 0 text encoding failed: {err_msg}")
        if not self.is_src_rank:
            tensor = torch.empty(shape, dtype=dtype, device=self.device)
        else:
            assert tensor is not None
            tensor = tensor.to(self.device).contiguous()
        dist.broadcast(tensor, src=0)
        return tensor

    def _run_rank0_and_broadcast(self, fn) -> torch.Tensor:
        raw: torch.Tensor | None = None
        error: Exception | None = None
        if self.is_src_rank:
            try:
                raw = fn()
            except Exception as exc:
                error = exc
        return self._broadcast_tensor(raw, error=error)


class Magi2Qwen35Encoder(Qwen35EncoderBase):
    """Qwen3.5 text encoder executed only on global rank 0 and broadcast to all ranks."""

    def __init__(
        self,
        *,
        checkpoint_dir: str,
        device: torch.device,
        param_dtype: torch.dtype = torch.bfloat16,
        skip_layer: int = 2,
        max_length: int = 7000,
        cpu_offload: bool = True,
        load_workers: int = 4,
    ) -> None:
        super().__init__(checkpoint_dir, device, param_dtype, cpu_offload)
        self.skip_layer = int(skip_layer)
        self.max_length = int(max_length)

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, padding_side="right")
        _isolate_cjk_characters(self.tokenizer)
        self.tokenizer_kwargs = {
            "padding": "longest",
            "truncation": True,
            "max_length": self.max_length,
            "return_tensors": "pt",
        }

        self._neg_cache_key: str | None = None
        self._neg_cache_embed: torch.Tensor | None = None
        self.model: Qwen3_5TextModel | None = None
        self.active_layers: int = 0

        if self.is_src_rank:
            self._load_rank0_model(load_workers=load_workers)

    def _load_rank0_model(self, *, load_workers: int) -> None:
        with open(os.path.join(self.checkpoint_dir, "config.json")) as f:
            raw_cfg = json.load(f)
        text_cfg_dict = dict(raw_cfg["text_config"])
        full_num_layers = int(text_cfg_dict["num_hidden_layers"])
        self.active_layers = full_num_layers - self.skip_layer
        if self.active_layers <= 0:
            raise ValueError(f"Invalid skip_layer={self.skip_layer} for {full_num_layers} layers")

        text_cfg_dict["num_hidden_layers"] = self.active_layers
        text_cfg_dict["layer_types"] = list(text_cfg_dict["layer_types"])[: self.active_layers]
        text_cfg = Qwen3_5TextConfig(**text_cfg_dict)

        with torch.device("meta"):
            model = Qwen3_5TextModel(text_cfg)

        state = load_qwen_state(model, read_weight_map(self.checkpoint_dir), _map_text_key, load_workers)
        target_device = torch.device("cpu") if self.cpu_offload else self.device
        for k in list(state.keys()):
            t = state.pop(k).to(device=target_device, dtype=self.param_dtype)
            if self.cpu_offload and k.startswith("layers."):
                t = t.pin_memory()
            state[k] = t

        model.load_state_dict(state, strict=True, assign=True)
        del state
        # Re-create non-persistent rotary buffers on real device (skipped when built under meta).
        model.rotary_emb = type(model.rotary_emb)(text_cfg).to(self.device)
        for p in model.parameters():
            p.requires_grad = False
        self.model = model.eval()
        logger.info(f"[magi2] loaded Qwen3.5 text encoder on rank 0 ({self.active_layers}/{full_num_layers} active layers, cpu_offload={self.cpu_offload})")

    @torch.no_grad()
    def _encode_single_rank0(self, prompt: str, num_ref_images: int = 0) -> torch.Tensor:
        assert self.model is not None
        tokens = self.tokenizer([prompt], return_offsets_mapping=num_ref_images > 0, **self.tokenizer_kwargs)
        input_ids = tokens["input_ids"]
        attention_mask_cpu = tokens["attention_mask"]
        length = int(attention_mask_cpu.sum().item())

        ids = input_ids if self.cpu_offload else input_ids.to(self.device)
        hidden_states = self.model.embed_tokens(ids).to(self.device, self.param_dtype)
        hidden_states = self._run_active_layers(self.model, hidden_states, attention_mask_cpu.to(self.device))
        if self.cpu_offload:
            gc.collect()
            torch_device_module.empty_cache()

        embeds = hidden_states[0, :length].contiguous()
        if not num_ref_images:
            return embeds
        # Append the pooled rows to the existing prompt broadcast.
        offsets = tokens["offset_mapping"][0]
        figures = [pool_figure_embedding(prompt=prompt, tokenizer=self.tokenizer, prompt_embeds=embeds, phrase=f"<Figure {i + 1}>", offsets=offsets) for i in range(num_ref_images)]
        return torch.cat((embeds, torch.stack(figures)))

    def encode(
        self,
        *,
        prompt: str,
        negative_prompt: str | None = None,
        use_guidance: bool = True,
        num_ref_images: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Encode prompt (+ optional negative prompt & Figure pooling) and share with all ranks."""
        prompt_embeds = self._run_rank0_and_broadcast(lambda: self._encode_single_rank0(prompt, num_ref_images))
        ref_special = None
        if num_ref_images:
            prompt_embeds, ref_special = prompt_embeds[:-num_ref_images], prompt_embeds[-num_ref_images:]

        neg_embeds: torch.Tensor | None = None
        if use_guidance:
            neg_text = negative_prompt or ""
            if neg_text == self._neg_cache_key and self._neg_cache_embed is not None:
                neg_embeds = self._neg_cache_embed
            else:
                neg_embeds = self._run_rank0_and_broadcast(lambda: self._encode_single_rank0(neg_text))
                self._neg_cache_key = neg_text
                self._neg_cache_embed = neg_embeds

        return prompt_embeds, neg_embeds, ref_special
