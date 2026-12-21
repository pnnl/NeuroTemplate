"""Saved test records and the rows actually forecast, excluding initialization."""
import hashlib
import json
from pathlib import Path

import pandas as pd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_evaluation(logger, cfg, frames, outputs, predictions):
    folder = Path(cfg.savedir) / "evaluation"
    folder.mkdir(exist_ok=True, parents=True)
    files = []
    batch = 0
    for i, frame in enumerate(frames):
        path = folder / f"test_{i}.csv"
        frame.drop(columns="sec_elapsed").to_csv(path, index_label="timestamp")
        logger.log_artifact(path, artifact_path="evaluation")
        h, n = cfg.history_steps, cfg.test_horizon_steps
        starts = list(range(h, len(frame) - n + 1, cfg.test_stride_steps))
        files.append(dict(csv=path.name, sha256=digest(path), first_targets=starts,
                          source=frame.attrs.get("path", path.name)))
        windows = []
        for start in starts:
            window = pd.DataFrame(predictions[batch], columns=outputs,
                                  index=frame.index[start:start + n])
            window.insert(0, "forecast_origin", frame.index[start - 1])
            windows.append(window)
            batch += 1
        path = folder / f"predictions_{i}.csv"
        pd.concat(windows).to_csv(path, index_label="timestamp")
        logger.log_artifact(path, artifact_path="evaluation")
    logger.log_dict(dict(files=files, horizon=cfg.test_horizon_steps),
                    name="evaluation/index.json")


def saved_records(folder):
    index = folder / "evaluation/index.json"
    if not index.exists():
        raise ValueError("Run lacks a verified test dataset. Provide --test CSV to reevaluate.")
    data = json.loads(index.read_text())
    records = {}
    for item in data["files"]:
        path = index.parent / item["csv"]
        if not path.exists() or digest(path) != item["sha256"]:
            raise ValueError(f"Saved test data changed or missing at {path}. Provide --test CSV.")
        records[item["sha256"]] = (str(path), item, data["horizon"])
    return records
