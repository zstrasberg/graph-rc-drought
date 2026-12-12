from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.preprocessing.spei_calculator import run
from src.paths import DATA_ROOT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute SPEI NetCDFs for one or more regions."
    )
    p.add_argument(
        "--regions",
        nargs="+",
        required=True,
        help="Region names, e.g. central_ca",
    )
    p.add_argument(
        "--base-dir",
        type=str,
        default=str(DATA_ROOT / "regions"),
        help="Base regional-data directory (default: GRAPH_RC_DATA_ROOT/regions).",
    )
    p.add_argument(
        "--timescale",
        type=int,
        default=13,
        help="SPEI timescale in timesteps (default: 13).",
    )
    p.add_argument(
        "--fit-freq",
        type=str,
        default="ME",
        help='fit_freq passed to spei.SI (default: "ME").',
    )
    p.add_argument(
        "--train-end",
        type=str,
        default="2010-01-01",
        help='Training end date (default: "2010-01-01").',
    )
    p.add_argument(
        "--n-jobs",
        type=int,
        default=32,
        help="Parallel jobs for joblib (default: 32).",
    )
    p.add_argument(
        "--recompute-calibs",
        action="store_true",
        help="Recompute calibration joblib files even if they already exist.",
    )
    return p.parse_args()


def main(
    regions: Sequence[str],
    *,
    base_dir: str | Path,
    timescale: int,
    fit_freq: str,
    train_end: str,
    n_jobs: int,
    recompute_calibs: bool,
) -> None:
    base_dir = Path(base_dir)
    failures = []

    for region in regions:
        print(f"\n=== Region: {region} ===")
        try:
            out_path = run(
                region=region,
                base_dir=base_dir,
                timescale=timescale,
                fit_freq=fit_freq,
                train_end=train_end,
                n_jobs=n_jobs,
                recompute_calibs=recompute_calibs,
            )
            print(f"[OK] wrote {out_path}")
        except FileNotFoundError as e:
            print(f"[SKIP] missing input for {region}: {e}")
            failures.append(region)
        except Exception as e:
            print(f"[FAIL] region {region}: {type(e).__name__}: {e}")
            failures.append(region)

    if failures:
        raise RuntimeError(
            "SPEI processing did not complete successfully for: "
            + ", ".join(failures)
        )


if __name__ == "__main__":
    args = parse_args()
    main(
        args.regions,
        base_dir=args.base_dir,
        timescale=args.timescale,
        fit_freq=args.fit_freq,
        train_end=args.train_end,
        n_jobs=args.n_jobs,
        recompute_calibs=args.recompute_calibs,
    )