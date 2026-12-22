"""Repeat training from the resolved seed, including draws across files."""
import torch

from neurotemplate.common.data_utils import compute_norm_stats
from neurotemplate.common.sampler import WindowSampler
from neurotemplate.modeling.pipeline import train_and_evaluate
from fake_logger import FakeLogger
from model_fixtures import NM_MAPPING, synthetic_df, trainable_cfg


def test_random_seed_replays_training_windows_and_weights(tmp_path, monkeypatch):
    frames = [synthetic_df(80), synthetic_df(60)]
    draws = []
    draw = WindowSampler.draw_starts

    def record(self):
        starts = draw(self)
        draws.extend(starts.tolist())
        return starts

    monkeypatch.setattr(WindowSampler, "draw_starts", record)

    def fit(seed):
        draws.clear()
        cfg = trainable_cfg(tmp_path, NM_MAPPING, seed=seed)
        logger = FakeLogger()
        result = train_and_evaluate(
            cfg=cfg, train_dfs=frames, dev_dfs=frames, test_dfs=frames,
            nm_mapping=NM_MAPPING, grad_masks={}, synth_cfg=None, freq_s=300.0,
            norm_stats=compute_norm_stats(frames[0], norm_type=cfg.norm_type), logger=logger)
        return logger.dicts["seeds.json"]["seed"], list(draws), result.dyn_sys.state_dict()

    seed, starts, weights = fit(-1)
    assert seed >= 0 and min(starts) < 80 <= max(starts)
    replay, again, state = fit(seed)
    assert replay == seed and again == starts
    torch.testing.assert_close(state, weights, rtol=0, atol=0)
    assert fit(seed + 1)[1] != starts
