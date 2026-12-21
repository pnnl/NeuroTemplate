import pytest

from neurotemplate.modeling.compare import common_windows, comparison_data


def test_only_complete_common_windows():
    starts, eligible = common_windows(20, 5, 3, 3, [([3, 12], 7), ([5, 11], 6)])
    assert starts == [5, 12] and eligible == 10
    assert common_windows(8, 5, 4, 1, []) == ([], 3)


def test_mismatched_data_requires_override(monkeypatch, tmp_path):
    monkeypatch.setattr("neurotemplate.modeling.compare.resolve_artifacts_dir", lambda _, run: run)
    monkeypatch.setattr("neurotemplate.modeling.compare.saved_records", lambda run: {run: None})
    with pytest.raises(ValueError, match="different datasets.*--test"):
        comparison_data(["a", "b"], None)
    path = tmp_path / "test.csv"
    path.write_text("test")
    assert comparison_data(["a", "b"], [str(path)])[0][1] == str(path)


def test_transition_alignment_and_integrated_heat():
    import pandas as pd
    from neurotemplate.modeling.ladder import zone_series
    frame = pd.DataFrame(dict(temp=[20.] * 5, command=[2., 0, 0, 0, 0],
                              weather=[2., 0, 0, 0, 0], meter=[0, 2., 0, 0, 0]))
    for every in [1, 2]:
        s = zone_series(frame, "temp", "weather", ["command", "meter"], ("meter",),
                        every, every / 12)
        assert s.inputs[:, 0].equal(s.inputs[:, 1])
        assert s.ambient.equal(s.inputs[:, 0])
        assert s.inputs[:, 1].sum() * s.dt_h == pytest.approx(2 / 12)


def test_forecast_errors_keep_bad_windows_visible():
    import numpy as np
    import pandas as pd
    from neurotemplate.metrics.forecast import statistics
    lead = np.tile([1, 2, 3], 2)
    origins = pd.to_datetime(["2026-01-01"] * 3 + ["2026-01-02"] * 3)
    rows = pd.DataFrame(dict(run="run", output="zone", window=np.repeat([0, 1], 3),
                             origin=origins, target=origins + pd.to_timedelta(lead, unit="h"),
                             lead=lead, prediction=[1., 1., 1., 2., 4., 6.],
                             measured=0., persistence=1.))
    scores, windows, leads = statistics(rows, 1)
    assert windows.trend_per_hour.tolist() == [0., 2.]
    assert scores.worst_window.item() == 1
    assert scores.rmse.item() == pytest.approx((59 / 6)**.5)
    assert leads.bias.tolist() == [1.5, 2.5, 3.5]
    rows.loc[4, "prediction"] = float("inf")
    scores, _, _ = statistics(rows, 12)
    assert scores.nonfinite.item() == 1 and scores.rmse.isna().all()
    assert scores.first_hour_rmse.isna().all()


def test_manifest_reorders_files_and_refuses_changed_or_incomplete_targets():
    import pandas as pd
    from neurotemplate.modeling.compare import manifest_starts

    frame = pd.DataFrame(index=pd.date_range("2026-05-01", periods=8, freq="5min"))
    mask = [True, False, False]
    schedule = dict(horizon=3, outputs=["room"], steps_per_hour=12,
                    files=[dict(id=0, sha256="a"), dict(id=1, sha256="b")],
                    windows=[dict(file=0, first_target=str(frame.index[4]),
                                  origin=str(frame.index[3]), event_mask=mask)])
    args = ([frame, frame], ["room"], 3, 12)
    requested = manifest_starts(schedule, [("b",), ("a",)], *args)
    assert requested == {"a": {4: mask}, "b": {}}
    assert common_windows(8, 3, 3, 3, [], requested["a"])[0] == [4]
    with pytest.raises(ValueError, match="Cannot honor"):
        common_windows(6, 3, 3, 3, [], requested["a"])
    with pytest.raises(ValueError, match="changed"):
        manifest_starts(schedule, [("b",), ("changed",)], *args)


def test_comparison_uses_origin_commands_and_disturbances_for_lead_one():
    import pandas as pd
    import torch
    from control_fixtures import make_sysid_cfg
    from neurotemplate.modeling.compare import forecast
    from neurotemplate.modeling.dynamics import _rollout_system

    class Pulse(torch.nn.Module):
        def forward(self, y, u, d):
            return u[:, -1] + d[:, -1]

    cfg = make_sysid_cfg(history_steps=2)
    frame = pd.DataFrame({"temp": [0.] * 4, "seconds": [0, 300, 600, 900],
                          "command": [0., 2., 0., 0.], "weather": [0., 3., 0., 0.],
                          "meter": [0., 0., 2., 0.]})
    # Endpoint heat is aligned in preprocessing, as documented for --test.
    frame["heat"] = frame.meter.shift(-1, fill_value=0.)
    for drive in ["command", "heat"]:
        mapping = {"Y": ["temp"], "U": [drive], "D": ["weather"], "t": ["seconds"]}
        model = _rollout_system(Pulse(), cfg, mapping)
        pred, _ = forecast(model, cfg, mapping, [frame], horizon=2)
        assert pred[0, :, 0].tolist() == [5., 0.]
