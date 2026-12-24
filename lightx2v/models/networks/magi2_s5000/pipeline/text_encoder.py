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

"""Qwen3.5-27B prompt features, as MAGI-2 was trained on them (the joint-suffix protocol).

The protocol's rules text, then one labelled slot per reference (``ref_N / figure_k: `` and the image, a video's
frames, or an audio's placeholder text), then the prompt go through Qwen's chat template; the features are layer 61's
hidden states (``skip_layer=2``) of the tokens from the prompt on, which have attended to every reference. Every rank
holds 1/world of the text layers (tensor parallel by heads), so each encode moves only that share to the device; the
vision tower stays whole on every rank.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import torch
import torch.distributed as dist

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.common.offload_utils import OffloadMode, OffloadUtils
from lightx2v.models.networks.magi2_s5000.common import print_rank_0
from lightx2v.models.networks.magi2_s5000.distributed.row_groups import node_tp_group
from lightx2v.models.networks.magi2_s5000.common.section_timer import flush, section

from .references import QWEN_VIDEO_FPS, load_image, qwen_video

RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n" "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n" "请结合参考素材理解后面的 User Prompt。\n\n"
)
USER_PROMPT_LABEL = "User Prompt:"
FEATURE_LAYER = 61
MAX_PROMPT_TOKENS = 16384
_SHARD_THREADS = 16


def shard_layers_for_tp(m: torch.nn.Module, group: dist.ProcessGroup) -> None:
    """Keep this rank's heads / MLP columns of every layer of the Qwen3.5 text model ``m`` (Megatron column/row split;
    forward hooks sum the row-parallel outputs over ``group``). The GQA kv head is replicated when there are more
    ranks than kv heads."""
    cfg, rank, world = m.config, group.rank(), group.size()
    kept: list[tuple[torch.Tensor, int, tuple[tuple[int, int], ...]]] = []

    def keep(p: torch.Tensor, dim: int, *spans: tuple[int, int]) -> None:
        kept.append((p, dim, spans))

    def narrow(p: torch.Tensor, dim: int, spans: tuple[tuple[int, int], ...]) -> None:
        p.data = torch.cat([p.data.narrow(dim, lo, hi - lo) for lo, hi in spans], dim)

    def all_reduce(_module, _inputs, out: torch.Tensor) -> None:
        dist.all_reduce(out, group=group)

    nq, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    assert nq % world == 0 and (nkv % world == 0 or world % nkv == 0), f"TP{world} cannot split {nq}/{nkv} heads"
    hq, hkv = nq // world, max(1, nkv // world)
    q0 = rank * hq
    kv0 = q0 // (nq // nkv)
    for layer, layer_type in zip(m.layers, cfg.layer_types):
        if layer_type == "full_attention":
            a, d = layer.self_attn, layer.self_attn.head_dim
            keep(a.q_proj.weight, 0, (2 * d * q0, 2 * d * (q0 + hq)))  # each head is [query | gate]
            keep(a.k_proj.weight, 0, (d * kv0, d * (kv0 + hkv)))
            keep(a.v_proj.weight, 0, (d * kv0, d * (kv0 + hkv)))
            keep(a.o_proj.weight, 1, (d * q0, d * (q0 + hq)))
            a.num_key_value_groups = hq // hkv
            a.o_proj.register_forward_hook(all_reduce)
        else:
            g = layer.linear_attn
            assert g.num_k_heads % world == 0 and g.num_v_heads % world == 0, f"TP{world} cannot split linear heads"
            hk, hv = g.num_k_heads // world, g.num_v_heads // world
            k = (g.head_k_dim * rank * hk, g.head_k_dim * (rank + 1) * hk)
            v = (g.head_v_dim * rank * hv, g.head_v_dim * (rank + 1) * hv)
            qkv = (k, (g.key_dim + k[0], g.key_dim + k[1]), (2 * g.key_dim + v[0], 2 * g.key_dim + v[1]))
            keep(g.in_proj_qkv.weight, 0, *qkv)
            keep(g.conv1d.weight, 0, *qkv)
            keep(g.in_proj_z.weight, 0, v)
            for p in (g.in_proj_b.weight, g.in_proj_a.weight, g.A_log, g.dt_bias):
                keep(p, 0, (rank * hv, (rank + 1) * hv))
            keep(g.out_proj.weight, 1, v)
            g.num_k_heads, g.num_v_heads = hk, hv
            g.key_dim, g.value_dim = g.head_k_dim * hk, g.head_v_dim * hv
            g.conv_dim = g.conv1d.groups = g.conv1d.in_channels = g.conv1d.out_channels = 2 * g.key_dim + g.value_dim
            g.out_proj.register_forward_hook(all_reduce)
        f = layer.mlp
        assert f.gate_proj.weight.shape[0] % world == 0, f"TP{world} cannot split the MLP"
        i = f.gate_proj.weight.shape[0] // world
        keep(f.gate_proj.weight, 0, (rank * i, (rank + 1) * i))
        keep(f.up_proj.weight, 0, (rank * i, (rank + 1) * i))
        keep(f.down_proj.weight, 1, (rank * i, (rank + 1) * i))
        f.down_proj.register_forward_hook(all_reduce)
    # The slices are faulted in from the checkpoint's mmap: many threads read a network disk much faster than one.
    with ThreadPoolExecutor(_SHARD_THREADS) as pool:
        list(pool.map(lambda job: narrow(*job), kept))


# MAGI2_TEXT_ATTN=fa3: the encoder's softmax attention (Qwen3.5's 16 full-attention layers and the vision tower) through
# the MUSA FlashAttention-3 kernels instead of torch sdpa, which the original code runs. The features then differ at
# bf16 rounding level, so this is measured against sdpa (speed and video) before it is used. A head size the kernels
# refuse falls back to sdpa, logged once.
_TEXT_ATTN = os.environ.get("MAGI2_TEXT_ATTN", "sdpa")
_FA3_NAME = "magi2_musa_fa3"  # no "flash" in it: transformers would route the vision tower to its varlen path


def _register_fa3() -> str:
    from flash_attn_interface import flash_attn_func
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask

    refused: set = set()

    def forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, is_causal=None, **kwargs):
        # query / key / value [batch, heads, length, head_dim]; the result goes back as [batch, length, heads, head_dim].
        head_dim = query.shape[-1]
        if attention_mask is None and head_dim not in refused:
            causal = getattr(module, "is_causal", False) if is_causal is None else is_causal
            try:
                q, k, v = (t.transpose(1, 2).contiguous() for t in (query, key, value))
                out = flash_attn_func(q, k, v, softmax_scale=scaling, causal=causal)
                return (out[0] if isinstance(out, tuple) else out), None
            except Exception as error:  # noqa: BLE001 - this head size stays on sdpa
                refused.add(head_dim)
                print_rank_0(f"[magi2 text] FA3 refused head_dim {head_dim}: {error}; sdpa for it")
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)

    AttentionInterface.register(_FA3_NAME, forward)
    AttentionMaskInterface.register(_FA3_NAME, flash_attention_mask)
    return _FA3_NAME


class Qwen35TextEncoder:
    def __init__(self, model_path: str, offload_mode: OffloadMode):
        from transformers import AutoProcessor, Qwen3_5Model

        self.device = str(PLATFORM.device())
        self.offload_mode = offload_mode
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        attn = _register_fa3() if _TEXT_ATTN == "fa3" else "sdpa"
        model = Qwen3_5Model.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation=attn, local_files_only=True)
        world = dist.get_world_size() if dist.is_initialized() else 1
        # The ranks that encode together (TP over the layers; the vision tower's images split among them).
        self._group: Optional[dist.ProcessGroup] = None
        if world > 1:
            # One node: TP over every rank. Several nodes: each node runs the same TP over its own ranks (Qwen3.5's 24
            # heads do not split 16 ways), on the node-local CP group the attention row split also uses: a second
            # device group over the same ranks hung MCCL's first all-to-all on S5000 (online note).
            group = node_tp_group()
            shard_layers_for_tp(model.language_model, group)
            world = group.size()
            self._group = group
        self.model = model.eval().requires_grad_(False)
        OffloadUtils.setup(self.model, offload_mode, self.device)
        print_rank_0(f"[magi2 text] Qwen3.5 loaded, tp={world}, attention {attn}")

    def _encode_ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _inputs(self, prompt: str, groups: list[dict]) -> tuple[dict, int]:
        """The chat-template tensors of ``prompt`` behind the reference slots ``groups``, and the index of the
        prompt's first token.

        The template trims the trailing whitespace of the message, and BPE can merge the label's newline into the
        prompt, so the tail after ``User Prompt:`` is rebuilt from the delimiter and the prompt tokenized apart, as the
        training extractor did."""
        from transformers.video_utils import VideoMetadata

        content, videos, counts = [{"type": "text", "text": RULES}], [], {"image": 0, "video": 0, "audio": 0}
        for slot, group in enumerate(groups, 1):
            kind = next(k for k in counts if f"{k}_path" in group)
            counts[kind] += 1
            name = "figure" if kind == "image" else kind
            content.append({"type": "text", "text": f"ref_{slot} / {name}_{counts[kind]}: "})
            if kind == "image":
                content.append({"type": "image", "image": load_image(group["image_path"])})
            elif kind == "video":
                frames, fps = qwen_video(group["video_path"], self.processor.video_processor)
                content.append({"type": "video", "video": frames})
                n, (width, height) = len(frames), frames[0].size
                videos.append(
                    VideoMetadata(
                        total_num_frames=n, fps=fps, width=width, height=height, duration=n / fps, frames_indices=list(range(n))
                    )
                )
            else:
                content.append({"type": "text", "text": "[音频素材]"})
            content.append({"type": "text", "text": "\n"})
        content.append({"type": "text", "text": f"{USER_PROMPT_LABEL}\n{prompt}"})
        options = {"cap_pixels_per_frame": False}
        if videos:
            options.update(video_metadata=videos, fps=QWEN_VIDEO_FPS)
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=options,
        )
        ids = inputs["input_ids"][0].tolist()
        label = self._encode_ids(USER_PROMPT_LABEL)
        label_at = next(i for i in range(len(ids) - len(label) + 1) if ids[i : i + len(label)] == label)
        separator = label_at + len(label)
        end_marker = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
        delimiter, prompt_ids = self._encode_ids("\n"), self._encode_ids(prompt)
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"at most {MAX_PROMPT_TOKENS} prompt tokens are supported, got {len(prompt_ids)}")
        replacement = delimiter + prompt_ids
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            old = inputs[key][0].tolist()
            fill = replacement if key == "input_ids" else [1 if key == "attention_mask" else 0] * len(replacement)
            inputs[key] = torch.tensor([old[:separator] + fill + old[prompt_end:]], dtype=inputs[key].dtype)
        return inputs, separator + len(delimiter)

    def _embed(self, inputs: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """``inputs_embeds`` and 3D positions, as HF's forward builds them, but running the vision tower one image or
        video at a time and writing each into the sequence in place: HF batches them all and keeps their features
        through every layer."""
        model, ids = self.model, inputs["input_ids"]
        embeds = model.get_input_embeddings()(ids)
        items = []  # (kind, pixels, grid, token positions) of every image / video, in sequence order
        for kind, pixels_key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
            if pixels_key not in inputs:
                continue
            grids = inputs[f"{kind}_grid_thw"]
            tokens = (grids.prod(-1) // model.visual.spatial_merge_size**2).tolist()
            slots = (ids[0] == getattr(model.config, f"{kind}_token_id")).nonzero().squeeze(1).split(tokens)
            items += zip([kind] * len(slots), inputs[pixels_key].split(grids.prod(-1).tolist()), grids.split(1), slots)
        # Each image / video runs the vision tower on one rank of the group, the largest first onto the least loaded
        # rank (attention makes a tower pass grow with the square of its patches), and its owner broadcasts the
        # features. Every rank used to run every tower pass, so the group's ranks also now agree on the features.
        n = self._group.size() if self._group is not None else 1
        me = dist.get_rank(self._group) if self._group is not None else 0
        load, owners = [0] * n, [0] * len(items)
        for j in sorted(range(len(items)), key=lambda j: -int(items[j][2].prod())):
            owners[j] = min(range(n), key=lambda r: load[r])
            load[owners[j]] += int(items[j][2].prod()) ** 2
        mine = {}
        for j, (kind, pixels, grid, at) in enumerate(items):
            if owners[j] == me:
                features = getattr(model, f"get_{kind}_features")(pixels.to(self.device), grid, return_dict=True)
                mine[j] = features.pooler_output[0].to(embeds.dtype).contiguous()
        for j, (kind, pixels, grid, at) in enumerate(items):
            feature = mine.pop(j, None)
            if n > 1:
                if feature is None:
                    feature = torch.empty(len(at), embeds.shape[-1], dtype=embeds.dtype, device=self.device)
                dist.broadcast(feature, src=dist.get_global_rank(self._group, owners[j]), group=self._group)
            embeds[0, at] = feature
        positions = model.compute_3d_position_ids(
            input_ids=ids,
            inputs_embeds=embeds,
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
            attention_mask=inputs["attention_mask"],
            mm_token_type_ids=inputs["mm_token_type_ids"],
        )
        return embeds, positions

    @torch.inference_mode()
    def encode(self, prompt: str, groups: list[dict] = ()) -> torch.Tensor:
        """[1, L, 5120] bf16 features of ``prompt`` read behind the reference slots ``groups`` (``reference_groups``
        entries), on the device of every rank."""
        # MAGI2_SECTION_TIMING=1: inputs = chat template and image preprocessing on the CPU; device = weights on and
        # off the device plus vision and llm; vision = the vision tower; llm = the language model.
        with section("text.inputs"):
            inputs, prompt_start = self._inputs(prompt, list(groups))
        # The pixels go to the device one image / video at a time.
        inputs = {k: v if k.startswith("pixel_values") else v.to(self.device) for k, v in inputs.items() if torch.is_tensor(v)}
        mask = inputs["attention_mask"]
        with section("text.device"), OffloadUtils.on_device(self.model, self.offload_mode, self.device):
            with section("text.vision"):
                embeds, positions = self._embed(inputs)
            with section("text.llm"):
                result = self.model(
                    inputs_embeds=embeds,
                    position_ids=positions,
                    attention_mask=mask,
                    use_cache=False,
                    output_hidden_states=[FEATURE_LAYER],
                )
            feature = result.hidden_states[-3][:, prompt_start:].to(torch.bfloat16).clone()
        flush(f"text encode, {mask.shape[1]} tokens")
        if not torch.isfinite(feature).all():
            raise ValueError("Qwen returned non-finite features")
        print_rank_0(f"[magi2 text] prompt tokens={feature.shape[1]}")
        return feature
