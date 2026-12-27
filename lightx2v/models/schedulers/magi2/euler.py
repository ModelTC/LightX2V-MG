# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 uses independent noise streams and separate audio/video Euler schedules."""

import math

import torch

from lightx2v.models.networks.magi2.modules.layers import sinusoidal_embedding_1d

from .euler_scheduler import sample_noise, shifted_schedule


class Magi2EulerScheduler:
    def __init__(self, seq, seed, steps, first_frame):
        device = seq.x.device
        self.video = sample_noise((48, *seq.grid), seed=seed, stream="base_video", device=device)
        self.audio = sample_noise((seq.av_len - seq.video_len, 64), seed=seed, stream="base_audio", device=device)
        self.start = int(first_frame is not None)
        if first_frame is not None:
            self.video[:, :1].copy_(first_frame)

        tv, ta = shifted_schedule(steps, 7.0), shifted_schedule(steps, 3.0)
        self.dv, self.da = (tv[:-1] - tv[1:]).to(device), (ta[:-1] - ta[1:]).to(device)
        self.embed = sinusoidal_embedding_1d(64, torch.stack((tv, ta)).flatten().to(device) * 1000).view(2, steps + 1, 64)
        self.features = torch.zeros_like(seq.x)
        self.begin = self.start * math.prod(seq.grid[1:])
        self.features[: self.begin] = self.embed[0, -1]
        self.features[seq.av_len : seq.valid] = self.embed[0, -1]

    def time_features(self, seq, i):
        self.features[self.begin : seq.video_len] = self.embed[0, i]
        self.features[seq.video_len : seq.av_len] = self.embed[1, i]
        return self.features

    def step(self, model, seq, i):
        prediction = seq.predict(model, self.video, self.audio, self.time_features(seq, i))
        self.update(i, *prediction)

    def update(self, i, v, a):
        self.video[:, self.start :].sub_(v[:, self.start :] * self.dv[i])
        self.audio.sub_(a * self.da[i])
