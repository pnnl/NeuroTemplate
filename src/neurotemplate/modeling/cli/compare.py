"""Publish a paired model evaluation to the current MLflow store."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from neurotemplate.common.tracking import load_mlflow
from neurotemplate.modeling.compare import compare_runs


def publish(ids, test, horizon="24h", stride="24h", name=None):
    mlflow = load_mlflow()
    rows, profiles, files, settings = compare_runs(ids, test, horizon, stride)
    for profile in profiles:
        source = mlflow.get_run(profile["run"])
        profile.update(training_s=source.data.metrics.get("train_time"),
                       experiment=source.info.experiment_id, name=source.info.run_name)
    experiment = mlflow.set_experiment("model_comparisons")
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=name) as run:
        mlflow.log_params(settings)
        mlflow.log_params({f"model_{i}": run_id for i, run_id in enumerate(ids)})
        mlflow.log_params({f"test_{f['id']}": f["source"] for f in files})
        mlflow.log_metric("paired_windows", rows.window.nunique())
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = folder / "data"
            data.mkdir()
            rows.to_csv(data / "forecasts.csv", index=False)
            from neurotemplate.modeling.comparison_report import write_report
            write_report(folder, rows, profiles, files, settings)
            mlflow.log_artifacts(tmp, artifact_path="comparison")
        return run.info.run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Two or more model run IDs")
    parser.add_argument("--test", nargs="+", required=True, help="Reevaluate all runs on these CSVs")
    parser.add_argument("--horizon", default="24h", help="Forecast duration (default 24h)")
    parser.add_argument("--stride", default="24h", help="Time between origins (default 24h)")
    parser.add_argument("--name", help="Comparison run name")
    args = parser.parse_args()
    try:
        run = publish(args.runs, args.test, args.horizon, args.stride, args.name)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f"MLflow experiment model_comparisons · run {run}")
