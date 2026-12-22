import json
from unittest.mock import Mock

from neurotemplate.metrics.physics import ScenarioResult
from neurotemplate.metrics.rollout import ChannelMetrics
from neurotemplate.modeling.pipeline import TestResults as Results, log_test_results


def test_tracked_keys_round_trip():
    labels = ["A B", "A/B", "温度", "!!!", "normalized", "temperature"]
    channels = [ChannelMetrics(name, float(i), 10) for i, name in enumerate(labels)]
    scenarios = [ScenarioResult("pulse", True, "", name, 8., 1.)
                 for name in ["x", "x_passed", "x_passed__1"]]

    def tracked(order):
        log = Mock()
        results = Results(order, [], 0.25, 0., physics=scenarios, persistence=channels)
        log_test_results(log, results, {"Y": labels})
        keys = next(call.args[0] for call in log.log_dict.call_args_list
                    if call.kwargs["name"].endswith("metric_keys.json"))
        return json.loads(json.dumps([log.log_metrics.call_args.args[0], keys]))

    values, keys = tracked(channels)
    assert [values, keys] == tracked(channels[::-1])
    assert values["test_rmse"] == values["test_normalized_rmse"] == 0.25
    assert values["test_temperature_rmse"] == 5
    assert {info["label"]: values[k] for k, info in keys.items()
            if info["statistic"] == "test__rmse"} == dict(zip(labels, range(6)))
    assert values["physics_pulse_x_passed__1"] == 8
    assert len([k for k in keys if k.startswith("physics_")]) == 6
    old = {"test_rmse": 0.25}
    for report in [old, values]:
        assert report.get("test_normalized_rmse", report.get("test_rmse")) == 0.25
