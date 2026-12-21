"""PYTHONPATH=tests uv run --extra dev python benchmarks/rollout.py [--reference]

Times include backward for trajectories, dev scoring for fits. Run each
mode in a fresh interpreter so peak RSS belongs to that mode.
"""
import resource
import statistics
import sys
import tempfile
import time
from unittest.mock import patch

import torch
from model_fixtures import NM_MAPPING, synthetic_df, trainable_cfg
from neurotemplate.common.data_utils import compute_norm_stats
from neurotemplate.modeling.experiment import fit_dynamics, set_seeds


def measure(label, fn):
    fn()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        result = fn()
        times.append(round((time.perf_counter() - start) * 1000, 2))
    print(label, "median ms", statistics.median(times), "range", min(times), max(times),
          flush=True)
    return result


def main(root):
    torch.set_num_threads(1)
    df = synthetic_df(400)
    cfg = trainable_cfg(root, NM_MAPPING, model="nssm", predicts="value", horizon="1h",
                        batch_size=32, log2_hidden_size=5, num_layers=2, iters=10)
    stats = compute_norm_stats(df, norm_type=cfg.norm_type)

    def fit():
        set_seeds(cfg.seed)
        return fit_dynamics(cfg, [df], [df], NM_MAPPING, {}, stats)[0]

    system = measure("fit", fit)
    for hours in (1, 8, 24):
        n = 12 * hours
        data = {key: torch.rand(32, n + 3, 1) for key in ("U", "D", "Y")}
        data["yn"] = data["Y"][:, :4]
        system.nsteps = n

        def step():
            system.zero_grad(set_to_none=True)
            system(data)["yn"].square().mean().backward()

        measure(f"{hours}h", step)
    print("ru_maxrss", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        if "--reference" in sys.argv:
            # Measure the ordinary windowed loop on the identical trained topology.
            with patch("neurotemplate.modeling.known_inputs.prepare_steps", lambda *_: None):
                main(directory)
        else:
            main(directory)
