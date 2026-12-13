from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python -m src.cli` from any cwd
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ensure_dirs, load_config
from src.data.cube import build_processed_cube, load_cube
from src.data.graph import ensure_graph_from_samples
from src.data.ingest_gee import ingest_gee_exports
from src.data.nass import download_nass_labels
from src.data.synthetic import generate_synthetic_cube
from src.experiments.runner import run_cutoff_sweep, run_full_suite, run_loso, summarize_predictions
from src.models.baselines import run_ml_baselines
from src.viz.figures import make_all_figures


def cmd_download_labels(args) -> int:
    cfg = load_config(args.config)
    labels = download_nass_labels(cfg)
    print(f"Wrote {len(labels)} county-year labels")
    return 0


def cmd_export_gee(args) -> int:
    from gee.python.export_all import main as gee_main

    argv = ["--config", args.config]
    if args.phase1:
        argv.append("--phase1")
    return gee_main(argv)


def cmd_ingest_gee(args) -> int:
    cfg = load_config(args.config)
    path = ingest_gee_exports(cfg)
    print(f"Processed cube: {path}")
    return 0


def cmd_build_cube(args) -> int:
    cfg = load_config(args.config)
    if args.tag == "demo":
        long_df = generate_synthetic_cube(cfg)
        path = build_processed_cube(long_df, cfg, tag="demo")
    else:
        path = ingest_gee_exports(cfg)
    print(f"Cube ready: {path}")
    return 0


def cmd_baselines(args) -> int:
    cfg = load_config(args.config)
    samples = load_cube(args.tag)
    preds = run_ml_baselines(samples, cfg)
    out = ensure_dirs()["preds"] / f"ml_preds_{args.tag}.csv"
    preds.to_csv(out, index=False)
    print(summarize_predictions(preds.assign(seed=cfg.project.seed, split="test")))
    return 0


def cmd_train(args) -> int:
    cfg = load_config(args.config)
    samples = load_cube(args.tag)
    graph = ensure_graph_from_samples(samples, cfg)
    ablations = [args.model] if args.model != "all" else ["full", "no_phys", "no_gov", "temporal_only"]
    from src.train import train_and_eval

    preds = train_and_eval(cfg, samples, graph, ablations=ablations, tag=args.tag)
    print(summarize_predictions(preds))
    return 0


def cmd_evaluate(args) -> int:
    cfg = load_config(args.config)
    samples = load_cube(args.tag)
    graph = ensure_graph_from_samples(samples, cfg)
    result = run_full_suite(cfg, samples, graph, tag=args.tag, quick=args.quick)
    print(result["summary"])
    return 0


def cmd_cutoffs(args) -> int:
    cfg = load_config(args.config)
    samples = load_cube(args.tag)
    graph = ensure_graph_from_samples(samples, cfg)
    out = run_cutoff_sweep(cfg, samples, graph, tag=args.tag)
    print(out.groupby("cutoff").size())
    return 0


def cmd_loso(args) -> int:
    cfg = load_config(args.config)
    samples = load_cube(args.tag)
    graph = ensure_graph_from_samples(samples, cfg)
    out = run_loso(cfg, samples, graph, tag=args.tag)
    print(out.groupby("loso_state").size())
    return 0


def cmd_figures(args) -> int:
    cfg = load_config(args.config)
    samples = load_cube(args.tag)
    paths = ensure_dirs()
    summary = _maybe_csv(paths["tables"] / f"table3_main_{args.tag}.csv")
    preds = _maybe_csv(paths["preds"] / f"dl_preds_{args.tag}.csv")
    cutoff = _maybe_csv(paths["preds"] / f"cutoff_sweep_{args.tag}.csv")
    cf = _maybe_csv(paths["preds"] / f"counterfactual_{args.tag}.csv")
    written = make_all_figures(cfg, samples, summary, preds, cutoff, cf)
    for p in written:
        print(p)
    return 0


def cmd_demo(args) -> int:
    cfg = load_config(args.config)
    print("Generating synthetic county-year cube (pipeline smoke test, not real NASS/GEE)...")
    long_df = generate_synthetic_cube(cfg)
    build_processed_cube(long_df, cfg, tag="demo")
    samples = load_cube("demo")
    graph = ensure_graph_from_samples(samples, cfg)
    result = run_full_suite(cfg, samples, graph, tag="demo", quick=True)
    make_all_figures(cfg, samples, result["summary"], result["dl"], None, result["counterfactual"])
    print("\nDemo metrics:")
    print(result["summary"].to_string(index=False))
    print("\nFigures written to figures/  |  tables to results/tables/")
    print("Replace demo cube with GEE+NASS outputs before writing real paper numbers.")
    return 0


def _maybe_csv(path: Path) -> pd.DataFrame | None:
    import pandas as pd

    if path.exists() and path.stat().st_size > 0:
        return pd.read_csv(path, dtype={"county_fips": str})
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agrigov-pinn", description="AgriGov-PINN research pipeline")
    p.add_argument("--config", default="default")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("download-labels")
    g = sub.add_parser("export-gee")
    g.add_argument("--phase1", action="store_true")
    sub.add_parser("ingest-gee")

    b = sub.add_parser("build-cube")
    b.add_argument("--tag", default="real", choices=["real", "demo"])

    bl = sub.add_parser("baselines")
    bl.add_argument("--tag", default="real")

    tr = sub.add_parser("train")
    tr.add_argument("--tag", default="real")
    tr.add_argument("--model", default="full")

    ev = sub.add_parser("evaluate")
    ev.add_argument("--tag", default="real")
    ev.add_argument("--quick", action="store_true")

    c = sub.add_parser("cutoffs")
    c.add_argument("--tag", default="real")
    lo = sub.add_parser("loso")
    lo.add_argument("--tag", default="real")
    fig = sub.add_parser("figures")
    fig.add_argument("--tag", default="real")
    sub.add_parser("demo")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ensure_dirs()
    dispatch = {
        "download-labels": cmd_download_labels,
        "export-gee": cmd_export_gee,
        "ingest-gee": cmd_ingest_gee,
        "build-cube": cmd_build_cube,
        "baselines": cmd_baselines,
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "cutoffs": cmd_cutoffs,
        "loso": cmd_loso,
        "figures": cmd_figures,
        "demo": cmd_demo,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
