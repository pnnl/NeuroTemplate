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
