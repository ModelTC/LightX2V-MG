# SPDX-License-Identifier: Apache-2.0
"""Queue, sampler parity, text reuse and output duration on the BW1000 resident path."""

import json
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.magi2.server import hygon_resident as service


def test_matching_presets():
    folder = Path(__file__).resolve().parents[2] / "configs/magi2/hygon_dcu"
    baseline = json.loads((folder / "magi2_bw1000_8gpu_sp8_ep8_bf16.json").read_text())
    for cards in (8, 16):
        config = json.loads((folder / f"magi2_bw1000_{cards}gpu_resident.json").read_text())
        assert config["request_defaults"] == baseline["request_defaults"]
        assert config["magi2_reference_precision"] and config["warmup"] and config["magi2_warmup_request_shape"]
        assert config["parallel"]["seq_p_size"] == config["parallel"]["ep_size"] == cards
        assert not config.get("taylor_skip_steps")
    assert len({prompt for _, _, prompt in service.SAMPLES}) == 3


def test_rank_zero_queue(tmp_path):
    pending = tmp_path / "pending"
    pending.mkdir()
    (pending / "a.json").write_text("{")
    (pending / "b.json").write_text('{"prompt":"bad","seed":false}')
    (pending / "c.json").write_text('{"prompt":"bad","seconds":1}')
    (pending / "d.json").write_text('{"prompt":"bad"}')
    (tmp_path / "d.mp4").touch()
    service.write_json(pending / "e.json", {"prompt": "coast"})
    service.write_json(pending / "f.json", {"prompt": "train", "seed": 9})
    assert service.next_job(tmp_path) == ("e", 42, "coast")
    assert len(list(pending.glob("*.rejected"))) == 4
    assert (pending / "e.running").exists()
    (tmp_path / "STOP").touch()
    assert service.next_job(tmp_path) == "stop"
    assert service.next_job(tmp_path) == ("f", 9, "train")


def test_trim_decoder_padding(tmp_path, monkeypatch):
    pytest.importorskip("triton")
    pytest.importorskip("av")
    from lightx2v.models.runners.magi2 import base_magi2_runner

    saved = {}
    monkeypatch.setattr(base_magi2_runner, "save_av_mp4", lambda **kw: saved.update(kw))
    result = dict(video=torch.arange(126), audio=torch.zeros(2, 218 * 1024), fps=25.0, sampling_rate=44100)
    service.save_clip(result, SimpleNamespace(seconds=5), tmp_path / "clip.mp4", {})
    assert saved["frames_thwc"].tolist() == list(range(125))
    assert saved["audio_waveform"].shape == (2, 220500)
    with pytest.raises(ValueError, match="shorter"):
        service.save_clip(result, SimpleNamespace(seconds=6), tmp_path / "clip.mp4", {})


def test_prompt_lru_and_reference_bypass():
    pytest.importorskip("triton")
    pytest.importorskip("transformers")
    from lightx2v.models.input_encoders.hf.magi2.joint_qwen35_encoder import Magi2JointQwen35Encoder

    encoder = object.__new__(Magi2JointQwen35Encoder)
    encoder._text_cache = OrderedDict()
    encoder.text_cache_size = 2
    encoder.is_src_rank = True
    encoder.is_distributed = False
    encoder.device = torch.device("cpu")
    calls = []

    def encode(prompt, groups):
        calls.append((prompt, groups))
        return torch.tensor(len(calls))

    encoder._encode_rank0 = encode
    assert [encoder.encode(prompt).item() for prompt in ("a", "b", "a", "c", "a", "b")] == [1, 2, 1, 3, 1, 4]
    assert encoder.encode("a", [{"image_path": "image.png"}]).item() == 5
    assert encoder.encode("a").item() == 1
