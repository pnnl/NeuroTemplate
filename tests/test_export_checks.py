"""Verification refuses what it cannot compare: non-finite values, wrong shapes, bad scales."""

import csv
import json
import shutil

import numpy as np
import pytest

from neurotemplate.export import policy as export_policy_module
from neurotemplate.export.runtime import Model, check_reference
from neurotemplate.export.verify import (
    AGREEMENT_TOL, Agreement, Rollout, compare, require_agreement,
)
from test_export import MAPPING, _blow_up, export, make_cfg

Y = MAPPING["Y"]
UNIT = {c: {"shift": 0.0, "stretch": 1.0} for c in Y}


def rollout(steps=5, width=2, y=None, state=None):
    return Rollout(y=np.zeros((steps, len(Y))) if y is None else y,
                   state=np.zeros((steps, width)) if state is None else state)


def test_matching_rollouts_agree_and_zero_width_states_compare():
    agreement = compare(rollout(width=0), rollout(width=0), Y, UNIT)
    assert agreement.state_error == 0.0 and agreement.y_error == {c: 0.0 for c in Y}


@pytest.mark.parametrize("candidate, match", [
    (rollout(y=np.full((5, 2), np.nan)), r"outputs: got is nan at step 0, north T"),
    (rollout(y=np.array([[0, 0]] * 4 + [[0, np.nan]])), r"got is nan at step 4, south T"),
    (rollout(state=np.array([[0, 0]] * 2 + [[0, np.inf]] + [[0, 0]] * 2)),
     r"state: got is inf at step 2, state\[1\]"),
    (rollout(state=np.zeros((5, 1))), r"state: cannot compare \(5, 1\)"),
    (rollout(state=np.zeros(2)), r"state: cannot compare \(2,\)"),
    (rollout(y=np.zeros((5, 1))), r"outputs: cannot compare \(5, 1\)"),
], ids=["all nan", "nan in a later channel", "inf in a state", "narrow state",
        "broadcastable state", "missing channel"])
def test_a_bad_candidate_against_a_finite_reference_is_refused(candidate, match):
    with pytest.raises(ValueError, match=match):
        compare(rollout(), candidate, Y, UNIT)


def test_a_difference_that_overflows_is_refused():
    big = np.full((5, 2), 1e308)
    with pytest.raises(ValueError, match="difference is inf"):
        compare(rollout(y=big), rollout(y=-big), Y, UNIT)


@pytest.mark.parametrize("stretch", [0.0, -1.0, np.nan, np.inf])
def test_a_scale_that_is_not_positive_and_finite_is_refused(stretch):
    stats = {**UNIT, "south T": {"shift": 0.0, "stretch": stretch}}
    with pytest.raises(ValueError, match="south T"):
        compare(rollout(), rollout(), Y, stats)


def test_the_guard_refuses_a_nan_in_any_channel():
    with pytest.raises(RuntimeError, match="REFUSING TO WRITE"):
        require_agreement(Agreement({"north T": 0.0, "south T": np.nan}, 0.0, 1.0), UNIT)


@pytest.mark.parametrize("error, passes", [
    (np.nextafter(AGREEMENT_TOL, 0), True),
    (AGREEMENT_TOL, True),
    (np.nextafter(AGREEMENT_TOL, 1), False),
])
def test_the_tolerance_is_inclusive(error, passes):
    for agreement in (Agreement({"north T": error, "south T": 0.0}, 0.0, 1.0),
                      Agreement({"north T": 0.0, "south T": 0.0}, error, 1.0)):
        if passes:
            require_agreement(agreement, UNIT)
        else:
            with pytest.raises(RuntimeError, match="REFUSING TO WRITE"):
                require_agreement(agreement, UNIT)


def test_a_single_invalid_policy_command_is_not_verified(tmp_path, monkeypatch):
    from control_fixtures import full_setup
    from neurotemplate.control.closed_loop import build_closed_loop
    from neurotemplate.control.policy import build_policy

    real = export_policy_module.Policy.act_batch

    def one_nan(self, windows):
        actions = real(self, windows)
        actions[len(actions) // 2, -1] = np.nan
        return actions

    monkeypatch.setattr(export_policy_module.Policy, "act_batch", one_nan)
    s = full_setup()
    cfg, sysid_cfg, nm, ns = s["cfg"], s["sysid_cfg"], s["nm"], s["norm_stats"]
    policy = build_policy(cfg, sysid_cfg, nm, ns)
    with pytest.raises(ValueError, match="policy graph commands: got is nan at window"):
        export_policy_module.export_policy(
            policy_node=policy, cl_system=build_closed_loop(s["dyn_node"], policy, cfg, sysid_cfg),
            cfg=cfg, sysid_cfg=sysid_cfg, nm_mapping=nm, norm_stats=ns,
            test_dfs=[s["frame"]], run_id="0" * 32, out_dir=tmp_path / "pkg",
            graph_format="torch")
    assert not (tmp_path / "pkg").exists()


# ── the standalone check a package ships ─────────────────────────


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("package")
    export(tmp_path, make_cfg(model="gru"), MAPPING)
    return tmp_path / "pkg"


def _edit_csv(path, edit):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    edit(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def _set_cell(row, column, value):
    def edit(rows):
        rows[row][column] = value
    return edit


def _drop_last_column(rows):
    for row in rows:
        del row[-1]


def _add_nan_column(rows):
    rows[0].append("extra")
    for row in rows[1:]:
        row.append("nan")


def _repeat_header(rows):
    rows[0][2] = rows[0][1]


def _ragged(rows):
    del rows[2][-1]


def _truncate(rows):
    del rows[2:]


def _zero_tolerance(path):
    document = json.loads(path.read_text())
    document["tolerance"]["y"]["south T"] = 0.0
    path.write_text(json.dumps(document))


@pytest.mark.parametrize("file, corrupt, match", [
    ("expected_output.csv", _set_cell(3, 2, "nan"), r"expected is nan at step 2, south T"),
    ("expected_state.csv", _set_cell(2, 1, "inf"), r"expected is inf at step 1, state\[0\]"),
    ("expected_output.csv", _drop_last_column, r"missing column\(s\) \['south T'\]"),
    ("expected_state.csv", _drop_last_column, r"missing column\(s\) \['.*\[\d+\]'\]"),
    ("REFERENCE.json", None, r"south T"),
    ("expected_output.csv", _add_nan_column, r"unexpected column\(s\) \['extra'\]"),
    ("expected_output.csv", _repeat_header, r"repeats a column name"),
    ("expected_output.csv", _ragged, r"row 1 has a different number of cells"),
    ("expected_output.csv", _truncate, r"has 1 rows; its REFERENCE.json promises 56"),
    ("expected_state.csv", _truncate, r"has 1 rows; its REFERENCE.json promises 56"),
    ("example_input.csv", _add_nan_column, r"unexpected column"),
    ("example_input.csv", _truncate, r"has 1 rows; its REFERENCE.json promises 60"),
], ids=["nan output", "inf state", "missing output column", "narrow state", "zero tolerance",
        "extra nan channel", "repeated header", "ragged row", "short outputs",
        "short state", "extra input", "short inputs"])
def test_standalone_check_refuses_a_corrupted_fixture(package, tmp_path, file, corrupt, match):
    copy = tmp_path / "pkg"
    shutil.copytree(package, copy)
    path = copy / "model" / "reference" / file
    if corrupt is None:
        _zero_tolerance(path)
    else:
        _edit_csv(path, corrupt)
    with pytest.raises(ValueError, match=match):
        check_reference(copy)


def test_standalone_check_passes_the_intact_package(package):
    assert all(check.ok for check in check_reference(package))


def test_a_diverging_model_stays_explicitly_unverified(tmp_path, monkeypatch):
    _blow_up(monkeypatch)
    export(tmp_path, make_cfg(), MAPPING, ask=lambda question: True)
    spec = json.loads((tmp_path / "pkg" / "model" / "model.json").read_text())
    assert spec["verified"] is False
    assert not (tmp_path / "pkg" / "model" / "reference").exists()
    assert check_reference(tmp_path / "pkg") == []
    with pytest.warns(UserWarning, match="UNVERIFIED"):
        Model(tmp_path / "pkg" / "model")


@pytest.fixture(scope="module")
def policy_package(tmp_path_factory):
    from control_fixtures import full_setup
    from neurotemplate.control.closed_loop import build_closed_loop
    from neurotemplate.control.policy import build_policy

    s = full_setup()
    cfg, sysid_cfg, nm, ns = s["cfg"], s["sysid_cfg"], s["nm"], s["norm_stats"]
    policy = build_policy(cfg, sysid_cfg, nm, ns)
    out = tmp_path_factory.mktemp("policy") / "pkg"
    export_policy_module.export_policy(
        policy_node=policy, cl_system=build_closed_loop(s["dyn_node"], policy, cfg, sysid_cfg),
        cfg=cfg, sysid_cfg=sysid_cfg, nm_mapping=nm, norm_stats=ns,
        test_dfs=[s["frame"]], run_id="0" * 32, out_dir=out, graph_format="torch")
    return out


@pytest.mark.parametrize("files", [["expected_actions.csv"], ["inputs.csv"],
                                   ["inputs.csv", "expected_actions.csv"]])
def test_standalone_check_refuses_a_truncated_policy_fixture(policy_package, tmp_path, files):
    assert all(check.ok for check in check_reference(policy_package))
    copy = tmp_path / "pkg"
    shutil.copytree(policy_package, copy)
    for file in files:
        _edit_csv(copy / "policy" / "reference" / file, _truncate)
    with pytest.raises(ValueError, match="has 1 rows; its REFERENCE.json promises"):
        check_reference(copy)


def test_output_named_state_has_its_own_tolerance(tmp_path):
    from test_export import HISTORY_STEPS, uniform_past

    mapping = {**MAPPING, "Y": ["state", "south T"]}
    export(tmp_path, make_cfg(model="gru", past=uniform_past(mapping, HISTORY_STEPS)), mapping)
    root = tmp_path / "pkg"
    assert check_reference(root)[0].ok
    path = root / "model" / "reference" / "REFERENCE.json"
    reference = json.loads(path.read_text())
    reference["tolerance"]["y"]["state"] = float("inf")
    path.write_text(json.dumps(reference))
    with pytest.raises(ValueError, match="output tolerance.*state"):
        check_reference(root)


def test_policy_refuses_extra_inputs(policy_package, tmp_path):
    root = tmp_path / "pkg"
    shutil.copytree(policy_package, root)
    directory = root / "policy" / "reference"
    _edit_csv(directory / "inputs.csv", _add_nan_column)
    with pytest.raises(ValueError, match="unexpected column"):
        check_reference(root)


def test_non_mpc_policy_cannot_relax_agreement(policy_package, tmp_path):
    root = tmp_path / "pkg"
    shutil.copytree(policy_package, root)
    path = root / "policy" / "reference" / "REFERENCE.json"
    reference = json.loads(path.read_text())
    reference["tolerance"]["share"] = 0.95
    path.write_text(json.dumps(reference))
    with pytest.raises(ValueError, match="Only an MPC"):
        check_reference(root)
