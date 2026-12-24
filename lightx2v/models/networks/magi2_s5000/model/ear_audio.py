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

import json
import os

import torch

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

EAR_VAE_RESCALE_MEAN = [
    0.281428,
    -0.370593,
    -0.437535,
    0.37782,
    -0.095442,
    0.501749,
    -0.315831,
    0.569752,
    -0.011751,
    -0.309654,
    0.189602,
    0.380165,
    2.925416,
    0.036917,
    0.076627,
    0.032991,
    -0.401373,
    -0.05359,
    -1.140908,
    -0.476451,
    0.085301,
    0.051448,
    -0.169446,
    0.021156,
    0.13893,
    0.010854,
    0.05007,
    0.09455,
    -0.107773,
    -0.105632,
    -0.996723,
    -0.12664,
    -0.007654,
    -0.356561,
    0.066203,
    -0.211219,
    -0.236035,
    0.145378,
    0.385907,
    0.383349,
    0.054871,
    0.202934,
    -0.028644,
    0.301909,
    0.388115,
    0.416813,
    0.213328,
    -0.086692,
    -0.312486,
    0.126221,
    -0.0078,
    -0.327086,
    -0.004827,
    0.18216,
    0.022198,
    -0.050723,
    0.270822,
    0.12113,
    0.130461,
    -0.101301,
    -0.075527,
    0.283484,
    -0.073229,
    0.093123,
]
EAR_VAE_RESCALE_STD = [
    0.591232,
    0.708813,
    0.644871,
    0.644612,
    0.664714,
    0.90377,
    0.553141,
    0.887494,
    0.547117,
    0.730213,
    0.925245,
    0.68527,
    1.599517,
    0.566148,
    0.627691,
    0.626137,
    0.707155,
    0.677308,
    0.937425,
    0.725358,
    0.819109,
    1.02231,
    0.683286,
    0.874312,
    0.643197,
    0.697992,
    0.698727,
    0.731127,
    0.843927,
    0.677414,
    0.860323,
    0.677441,
    0.441164,
    0.68377,
    0.618279,
    0.71227,
    0.771786,
    0.782446,
    0.802332,
    0.798908,
    0.613993,
    0.778259,
    0.498989,
    0.571995,
    1.216053,
    0.785906,
    0.731537,
    0.607021,
    0.707177,
    0.628568,
    0.63285,
    0.923336,
    0.711742,
    0.672849,
    0.653955,
    0.581674,
    0.552624,
    0.649543,
    0.671609,
    0.747089,
    0.633737,
    0.699687,
    0.644773,
    0.617391,
]
class EARAudioFeatureExtractor:
    """εar-VAE (44.1 kHz, 1024x downsampling) for decoding 400B audio latents."""

    def __init__(self, model_dir: str):
        from lightx2v.models.networks.magi2_s5000.model.ear_vae import EAR_VAE

        self.device = (
            str(PLATFORM.device(PLATFORM.current_device())) if PLATFORM.is_available() else "cpu"
        )
        with open(os.path.join(model_dir, "config", "model_config.json")) as f:
            full_cfg = json.load(f)
        self.vae_model = EAR_VAE(model_config=full_cfg)
        weight_path = os.path.join(model_dir, "pretrained_weight", "ear_vae_44k.pyt")
        self.vae_model.load_state_dict(
            torch.load(weight_path, map_location="cpu", weights_only=False)
        )
        self.vae_model.to(self.device).eval()
        self.sample_rate = 44100
        self.downsampling_ratio = full_cfg["downsampling_ratio"]
        self.rescale_mean = torch.tensor(
            EAR_VAE_RESCALE_MEAN, dtype=torch.float32, device=self.device
        ).view(1, -1, 1)
        self.rescale_std = torch.tensor(
            EAR_VAE_RESCALE_STD, dtype=torch.float32, device=self.device
        ).view(1, -1, 1)
        print(f"[magi2] EAR audio VAE loaded (sr={self.sample_rate}, ds_ratio={self.downsampling_ratio})")

    def decode(self, latents):
        latents = latents * self.rescale_std + self.rescale_mean
        with torch.no_grad():
            return self.vae_model.decode(latents)
