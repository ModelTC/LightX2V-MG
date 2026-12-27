# SPDX-License-Identifier: Apache-2.0
"""Keep the WeightModule CUDA kernels out of the multi-platform import path."""

from lightx2v.utils.registry_factory import RUNNER_REGISTER


@RUNNER_REGISTER("magi2")
@RUNNER_REGISTER("magi2-preview")
def build_magi2_runner(config):
    variant = config.get("model_variant")
    if variant == "base":
        from .module_runner import Magi2Runner as Runner
    elif variant == "preview":
        from .module_runner import Magi2PreviewRunner as Runner
    elif config["model_cls"] == "magi2-preview":
        from .preview_runner import Magi2PreviewRunner as Runner
    else:
        from .magi2_runner import Magi2Runner as Runner

    return Runner(config)
