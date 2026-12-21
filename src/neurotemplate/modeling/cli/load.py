"""
Load a trained model from an MLflow run, evaluate it on a dataset the caller
points at, and optionally plot. Python callers use modeling.load.evaluate_run.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

from neurotemplate.common.data_utils import get_grad_masks
from neurotemplate.metrics.rollout import skill
from neurotemplate.modeling.experiment import set_seeds
from neurotemplate.modeling.gradient_sampling import SampledGradientPenalty, SetpointSignError
from neurotemplate.modeling.load import evaluate_trained, load_trained_dynamics
from neurotemplate.modeling.contract import contract_model
from neurotemplate.modeling.pipeline import render_reportcard, trained_heads, write_reportcard
from neurotemplate.hooks import load_modeling_hooks

from neurotemplate._typing import beartype


def _eval_grad_penalty(dyn_sys, cfg, grad_masks, nm_mapping, norm_stats, raw_dfs):
    """Compute the raw (gain=1) gradient sign penalty."""
    penalty = SampledGradientPenalty(
        model=contract_model(dyn_sys), nm_mapping=nm_mapping, norm_stats=norm_stats,
        grad_mapping=grad_masks,
        n_samples=cfg.grad_n_samples,
        device=cfg.device,
        cfg=cfg,
    )

    h = cfg.history_steps
    reference = None
    if penalty.fixed:
        windows = [torch.tensor(df[nm_mapping["U"]].to_numpy(), dtype=torch.float32)
                   .unfold(0, h, h).transpose(1, 2) for df in raw_dfs if len(df) >= h]
        if windows:
            reference = torch.cat(windows)
    return penalty.compute(reference).item()


def _parse_data_arg(raw: str) -> list[str]:
    """Accept a single path, comma-separated paths, or a JSON list.

    The MLflow-stored config round-trips lists already (via
    `_parse_value`'s ast.literal_eval fallback), so this only matters for
    CLI-typed values where shell quoting makes JSON awkward.
    """
    text = raw.strip()
    if text.startswith("["):
        paths = json.loads(text)
        if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
            raise ValueError(f"--data argument must be a list of strings, got {raw!r}")
        return paths
    return [p.strip() for p in text.split(",") if p.strip()]


def get_cli_args(argv) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load trained model and run it on the pointed-at data."
    )
    parser.add_argument("--run_id", type=str, required=True,
                        help="Run ID to load (not full path).")
    parser.add_argument("--run_dir", type=str, default=None,
                        help="Optional override for the artifacts directory.")
    parser.add_argument("--weights", type=str, default=None,
                        help="Optional explicit path to weights.")
    parser.add_argument("--data", type=str,
                        required=True,
                        help="Test CSV(s) to evaluate the model on. Single "
                             "path, comma-separated list, or JSON array.")
    parser.add_argument("--timestep_tolerance_seconds", type=float, default=None,
                        help="Allowed deviation per interval in seconds (default: saved setting, "
                             "normally 10). Use 0 for exact spacing.")
    parser.add_argument("--grad_path", type=str, default=None,
                        help="Override grad_path for gradient penalty evaluation.")
    parser.add_argument("--plot_dir", type=str, default=None,
                        help="Output directory for plots (errors if it exists).")
    parser.add_argument("--no_synth", action="store_true", default=False,
                        help="Skip synthetic scenario evaluation/plot.")
    return parser.parse_args(argv)


@beartype
def main() -> None:
    args = get_cli_args(sys.argv[1:])

    if args.weights is None and args.run_dir is None:
        print("Loading dynamics & weights from MLflow run...")

    dyn_sys, cfg, nm_mapping, norm_stats = load_trained_dynamics(
        run_id=args.run_id, run_dir=args.run_dir, weights=args.weights,
    )

    if args.timestep_tolerance_seconds is not None:
        cfg.timestep_tolerance_seconds = args.timestep_tolerance_seconds
    set_seeds(cfg.seed)

    grad_path_for_eval = args.grad_path or cfg.grad_path
    grad_masks = get_grad_masks(grad_path=grad_path_for_eval, nm_mapping=nm_mapping)

    # --no_synth → opt out by passing synth_cfg=None;
    # otherwise compute from nt_model, if it says how.
    hooks = load_modeling_hooks(cfg)
    synth_cfg = (hooks.synth_cfg(nm_mapping, norm_stats)
                 if not args.no_synth and hasattr(hooks, "synth_cfg") else None)

    # Plot dir
    if args.plot_dir is not None:
        plot_run_dir = Path(args.plot_dir).expanduser()
        if plot_run_dir.exists():
            raise FileExistsError(f"Plot directory already exists: {plot_run_dir}")
    else:
        plot_run_dir = Path(cfg.plots_dir) / datetime.now().strftime("%b%d_%H_%M")
    plot_run_dir.mkdir(parents=True, exist_ok=True)

    data_paths = _parse_data_arg(args.data)

    test_results, raw_dfs = evaluate_trained(
        cfg, dyn_sys, data_paths, norm_stats, nm_mapping,
        synth_cfg, plot_run_dir, args.run_id,
    )

    print(f"Normalized RMSE: {test_results.normalized_rmse:.4f}")

    print("\nPer-channel RMSE (physical units), model vs persistence:")
    persistence_rmse = {m.name: m.rmse for m in test_results.persistence}
    for m in test_results.metrics:
        print(f"  {m.name}: {m.rmse:.4f} vs {persistence_rmse[m.name]:.4f}, "
              f"skill {skill(m.rmse, persistence_rmse[m.name]):.2f}")

    grad_penalty = None
    if grad_masks:
        try:
            grad_penalty = _eval_grad_penalty(dyn_sys, cfg, grad_masks, nm_mapping, norm_stats, raw_dfs)
        except SetpointSignError as exc:
            print(f"\nGrad Penalty (raw): N/A ({exc})")
        else:
            print(f"\nGrad Penalty (raw): {grad_penalty:.6f}")
    else:
        print("\nGrad Penalty (raw): N/A (no grad_path)")

    with open(plot_run_dir / "stats.dat", "w", encoding="utf-8") as f:
        f.write(f"rmse {test_results.normalized_rmse:.6f}\n")
        if grad_penalty is not None:
            f.write(f"grad_penalty_raw {grad_penalty:.6f}\n")

    md = render_reportcard(
        cfg=cfg, dyn_sys=dyn_sys, test_results=test_results,
        norm_stats=norm_stats, nm_mapping=nm_mapping,
        head_stack=trained_heads(dyn_sys, norm_stats),
        run_name=args.run_id,
        split_sizes={"test": {
            "rows": sum(len(d) for d in raw_dfs), "files": len(raw_dfs),
        }},
    )
    write_reportcard(md, plot_run_dir)


if __name__ == "__main__":
    main()
