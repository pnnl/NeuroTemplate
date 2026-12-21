"""Publish a paired model evaluation to the current MLflow store."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from neurotemplate.common.tracking import load_mlflow
from neurotemplate.modeling.compare import compare_runs


def publish(ids, test=None, horizon=None, name=None, schedule=None):
    mlflow = load_mlflow()
    rows, profiles, manifest, continuous = compare_runs(ids, test, horizon, schedule)
    for profile in profiles:
        source = mlflow.get_run(profile["run"])
        profile.update(training_s=source.data.metrics.get("train_time"),
                       experiment=source.info.experiment_id, name=source.info.run_name)
    experiment = mlflow.set_experiment("model_comparisons")
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=name) as run:
        mlflow.log_params({"horizon_steps": manifest["horizon"], "models": len(ids)})
        mlflow.log_metric("paired_windows", len(manifest["windows"]))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = folder / "data"
            data.mkdir()
            continuous.to_csv(data / "continuous.csv", index=False)
            rows.to_csv(data / "forecasts.csv", index=False)
            (data / "manifest.json").write_text(json.dumps(dict(manifest, profiles=profiles), indent=2))
            from neurotemplate.modeling.comparison_report import write_report
            write_report(folder, rows, profiles, manifest)
            mlflow.log_artifacts(tmp, artifact_path="comparison")
        return run.info.run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Two or more model run IDs")
    parser.add_argument("--test", nargs="+", help="Reevaluate all runs on these CSVs")
    parser.add_argument("--horizon", help="Common forecast duration, e.g. 24h")
    parser.add_argument("--starts", type=Path, help="Replay a comparison manifest JSON")
    parser.add_argument("--name", help="Comparison run name")
    args = parser.parse_args()
    try:
        schedule = json.loads(args.starts.read_text()) if args.starts else None
        run = publish(args.runs, args.test, args.horizon, args.name, schedule)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f"MLflow experiment model_comparisons · run {run}")
