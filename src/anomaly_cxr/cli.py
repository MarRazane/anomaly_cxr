"""Small CLI; command functions are also usable directly from notebooks."""

import argparse
import sys
from pathlib import Path

from . import __version__
from .artifacts import ENCODERS, SPLITS, embedding_path, read_json, versions
from .config import load_config


def parser():
    root = argparse.ArgumentParser(
        prog="anomaly-cxr", description="Normal-only k-NN chest radiograph experiments"
    )
    root.add_argument("--version", action="version", version=__version__)
    root.add_argument(
        "--config", help="Custom TOML config (default: auto-find configs/default.toml)"
    )
    commands = root.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status", help="Show paths, dependencies, and missing artifacts")
    status.add_argument("--check", action="store_true", help="Also validate all analysis inputs")
    report = commands.add_parser(
        "report", help="Read saved summary tables; no images or models needed"
    )
    report.add_argument("--results-dir", type=Path, help="Directory containing final_summary.json")
    prepare = commands.add_parser("prepare", help="Build image-level normal/abnormal splits")
    prepare.add_argument("--force", action="store_true")
    extract = commands.add_parser("extract", help="Extract frozen encoder embeddings")
    extract.add_argument("--encoder", choices=["all", *ENCODERS], default="all")
    extract.add_argument("--split", choices=SPLITS, action="append", help="Repeat to select splits")
    extract.add_argument("--force", action="store_true")
    imported = commands.add_parser("import-artifacts", help="Import flat CSV/NPY Kaggle exports")
    imported.add_argument("--source", type=Path, required=True)
    imported.add_argument("--force", action="store_true")
    bootstrap = commands.add_parser("bootstrap", help="Paired image bootstrap")
    bootstrap.add_argument("--resamples", "--B", type=int)
    bootstrap.add_argument("--force", action="store_true")
    commands.add_parser("summary", help="Generate summary JSON, per-class CSV, and LaTeX rows")
    ablation = commands.add_parser("ablation", help="Run the configured k/metric sensitivity grid")
    ablation.add_argument("--force", action="store_true", help="Recompute cached scores")
    commands.add_parser("operating-point", help="Repeated normal-only threshold calibration")
    figures = commands.add_parser("figures", help="Generate ROC and per-class figures")
    figures.add_argument(
        "--qualitative", action="store_true", help="Also load DICOM example images"
    )
    run = commands.add_parser("run", help="Run preparation, extraction, and all analyses")
    run.add_argument(
        "--skip-extraction", action="store_true", help="Use existing splits/embeddings"
    )
    run.add_argument("--resamples", type=int)
    run.add_argument("--force", action="store_true", help="Rebuild relevant stages")
    run.add_argument("--qualitative", action="store_true")
    return root


def show_report(folder):
    path = folder / "final_summary.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run summary, or use --results-dir result for archived results."
        )
    value = read_json(path)
    print(f"Saved results: {folder.resolve()} (read-only; inputs are not revalidated)")
    print(f"{'Encoder':<14} {'AUROC [95% CI]':<26} {'Rare':>7} {'Common':>8}")
    for display, _ in ENCODERS.values():
        row = value[display]
        lo, hi = row["overall_ci"]
        interval = f"{row['overall_auroc']:.3f} [{lo:.3f}, {hi:.3f}]"
        print(f"{display:<14} {interval:<26} {row['rare_mean']:>7.3f} {row['common_mean']:>8.3f}")
    paired = value["paired_overall_diff"]
    print(
        f"Paired AUROC difference (RAD-DINO minus ResNet-50): {paired['diff']:.3f}, "
        f"95% CI [{paired['ci'][0]:.3f}, {paired['ci'][1]:.3f}]"
    )
    return value


def show_status(cfg, check=False):
    print(f"Config: {cfg.path}\nRun: {cfg.run_dir}")
    inputs = [("labels", cfg.labels_csv), ("image directory", cfg.image_dir)]
    inputs.extend((split, cfg.directory("splits") / f"{split}.csv") for split in SPLITS)
    inputs.extend(
        (f"{encoder}/{split}", embedding_path(cfg, split, encoder))
        for encoder in ENCODERS
        for split in SPLITS
    )
    for name, path in inputs:
        print(f"{'OK' if path.exists() else 'MISSING':7} {name}: {path}")
    print("Installed versions:", versions())
    if check:
        from .data import load_data

        load_data(cfg)
        print("Analysis input validation passed")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.command == "status":
            show_status(cfg, args.check)
        elif args.command == "report":
            folder = args.results_dir if args.results_dir else cfg.directory("tables")
            if args.results_dir is None and not (folder / "final_summary.json").exists():
                archived = Path(__file__).resolve().parents[2] / "result"
                if (archived / "final_summary.json").is_file():
                    folder = archived
            show_report(folder)
        elif args.command == "prepare":
            from .data import prepare

            prepare(cfg, force=args.force)
        elif args.command == "extract":
            from .encoders import extract

            extract(cfg, encoder=args.encoder, splits=args.split, force=args.force)
        elif args.command == "import-artifacts":
            from .data import import_artifacts

            import_artifacts(cfg, args.source, force=args.force)
        else:
            from . import analysis
            from .data import load_data

            if args.command == "run" and not args.skip_extraction:
                from .data import prepare
                from .encoders import extract

                prepare(cfg, force=args.force)
                extract(cfg, force=args.force)
            data = load_data(cfg)
            if args.command in {"bootstrap", "run"}:
                analysis.bootstrap(cfg, data, resamples=args.resamples, force=args.force)
            if args.command in {"summary", "run"}:
                analysis.summary(cfg, data)
            if args.command in {"ablation", "run"}:
                analysis.ablation(cfg, data, force=args.force)
            if args.command in {"operating-point", "run"}:
                analysis.operating_points(cfg, data)
            if args.command in {"figures", "run"}:
                from .figures import figures

                figures(cfg, data, qualitative=args.qualitative)
        return 0
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
