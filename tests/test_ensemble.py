"""
The seed ensemble: pipeline.train_and_evaluate trains cfg.ensemble_seeds
models (at cfg.seed, cfg.seed + 1, ...) and reports the spread across them.

Every number the reportcard prints is otherwise a single seed's draw. These are
the two claims that matter:

  - ensemble_seeds=1 reproduces today's single-model behaviour exactly (no
    ensemble, no extra section).
  - ensemble_seeds=3 trains two more models but does not change the primary
    (seed + 0) one: same weights, same metrics, whether or not a spread is
    also being computed — and the spread it adds is a real "Seed ensemble
    spread" section on the reportcard.

Both are checked with a real (tiny) run through train_and_evaluate rather
than a mock, since the whole point is the wiring between "trained N models"
and "the primary's artifact is untouched".
"""

import numpy as np
import pandas as pd
import torch

from neurotemplate.common.data_utils import compute_norm_stats
from neurotemplate.common.sampler import WindowSampler
from neurotemplate.modeling import pipeline
from neurotemplate.modeling.config import ModelingConfig as Config
from neurotemplate.modeling.pipeline import TrainedModel, train_and_evaluate
from fake_logger import FakeLogger
from model_fixtures import trainable_cfg

NM_MAPPING = {"Y": ["y0"], "U": ["u0"], "D": ["d0"], "t": ["sec_elapsed"]}


def _synthetic_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "y0": rng.normal(20.0, 2.0, n),
        "u0": rng.uniform(0.0, 1.0, n),
        "d0": rng.normal(15.0, 5.0, n),
        "sec_elapsed": np.arange(n) * 300.0,
    })


def _make_cfg(savedir, **over) -> Config:
    return trainable_cfg(savedir, NM_MAPPING, **{"seed": 123, **over})


def _run(cfg: Config) -> TrainedModel:
    df = _synthetic_df()
    norm_stats = compute_norm_stats(df, norm_type=cfg.norm_type)
    dfs = [df]
    return train_and_evaluate(
        cfg=cfg,
        train_dfs=dfs, dev_dfs=dfs, test_dfs=dfs,
        nm_mapping=NM_MAPPING, norm_stats=norm_stats,
        grad_masks={}, synth_cfg=None, freq_s=300.0,
        logger=FakeLogger(),
    )


def test_ensemble_seeds_three_reports_a_spread_without_disturbing_the_primary(tmp_path):
    """The primary model must come out identical whether or not more seeds
    train after it — the ensemble adds error bars, it does not change what
    artifact you get. This would fail if the extra seeds' training leaked
    into the primary's RNG state."""
    result_one = _run(_make_cfg(tmp_path / "one", ensemble_seeds=1))
    result_three = _run(_make_cfg(tmp_path / "three", ensemble_seeds=3))

    state_one = result_one.dyn_sys.state_dict()
    state_three = result_three.dyn_sys.state_dict()
    assert state_one.keys() == state_three.keys()
    for key in state_one:
        assert torch.equal(state_one[key], state_three[key]), (
            f"primary model's {key!r} differs with ensemble_seeds=3"
        )
    assert result_one.best_dev_loss == result_three.best_dev_loss

    assert result_one.ensemble is None
    ensemble = result_three.ensemble
    assert ensemble is not None
    assert ensemble.n_seeds == 3
    assert "y0" in ensemble.rmse
    spread = ensemble.rmse["y0"]
    assert spread.min <= spread.median <= spread.max

    reportcard_three = (tmp_path / "three" / "reportcard.md").read_text()
    assert "## Seed ensemble spread" in reportcard_three
    reportcard_one = (tmp_path / "one" / "reportcard.md").read_text()
    assert "Seed ensemble spread" not in reportcard_one


# ── Each member's own sampling stream ─────────────────────────────

class _Recorder:
    """Every training sampler's (file, row) window starts, one list per sampler
    in the order the samplers are made, and every model `fit_dynamics` returns.
    Keyed by the sampler itself, which keeps it alive so no two share an id."""

    def __init__(self, monkeypatch, file_lengths: list[int]):
        self.streams, self.states = {}, []
        offsets = np.cumsum([0] + file_lengths)
        draw_starts = WindowSampler.draw_starts

        def recording(sampler):
            starts = draw_starts(sampler)
            files = np.searchsorted(offsets, starts.numpy(), side="right") - 1
            self.streams.setdefault(sampler, []).extend(
                zip(files.tolist(), (starts.numpy() - offsets[files]).tolist()))
            return starts
        monkeypatch.setattr(WindowSampler, "draw_starts", recording)

        fit_dynamics = pipeline.fit_dynamics

        def keeping(*args, **kwargs):
            dyn_sys, best = fit_dynamics(*args, **kwargs)
            self.states.append({k: v.clone() for k, v in dyn_sys.state_dict().items()})
            return dyn_sys, best
        monkeypatch.setattr(pipeline, "fit_dynamics", keeping)


TWO_FILES = [_synthetic_df(80), _synthetic_df(60)]


def _run_recorded(cfg: Config, monkeypatch) -> tuple[_Recorder, FakeLogger]:
    recorder, logger = _Recorder(monkeypatch, [len(df) for df in TWO_FILES]), FakeLogger()
    train_and_evaluate(
        cfg=cfg, train_dfs=TWO_FILES, dev_dfs=TWO_FILES, test_dfs=TWO_FILES,
        nm_mapping=NM_MAPPING, grad_masks={}, synth_cfg=None, freq_s=300.0,
        norm_stats=compute_norm_stats(TWO_FILES[0], norm_type=cfg.norm_type), logger=logger)
    monkeypatch.undo()
    return recorder, logger


def test_each_member_draws_its_own_repeatable_windows(tmp_path, monkeypatch):
    cfg = _make_cfg(tmp_path, ensemble_seeds=3)
    first, logger = _run_recorded(cfg, monkeypatch)
    again, _ = _run_recorded(cfg, monkeypatch)
    streams = list(first.streams.values())
    assert len(streams) == 3
    assert {file for file, _ in streams[0]} == {0, 1}
    assert streams[0] != streams[1] != streams[2] != streams[0]
    assert streams == list(again.streams.values())
    assert logger.dicts["seeds.json"] == {"base_seed": 123, "member_seeds": [123, 124, 125]}


def test_each_member_matches_a_standalone_run_at_its_seed(tmp_path, monkeypatch):
    ensemble, _ = _run_recorded(_make_cfg(tmp_path / "e", ensemble_seeds=3), monkeypatch)
    for i, stream in enumerate(ensemble.streams.values()):
        alone, _ = _run_recorded(_make_cfg(tmp_path / str(i), seed=123 + i), monkeypatch)
        assert list(alone.streams.values()) == [stream]
        for key, value in alone.states[0].items():
            assert torch.equal(value, ensemble.states[i][key]), f"member {i}: {key}"


def test_a_random_seed_is_resolved_once_and_replays(tmp_path, monkeypatch):
    drawn, logger = _run_recorded(_make_cfg(tmp_path / "a", seed=-1, ensemble_seeds=2),
                                  monkeypatch)
    base = logger.dicts["seeds.json"]["base_seed"]
    assert base >= 0 and logger.dicts["seeds.json"]["member_seeds"] == [base, base + 1]
    replay, _ = _run_recorded(_make_cfg(tmp_path / "b", seed=base, ensemble_seeds=2),
                              monkeypatch)
    assert list(drawn.streams.values()) == list(replay.streams.values())
