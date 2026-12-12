#!/usr/bin/env python3
"""Run NEWHOPE download + reduction for all nights in the RENEW survey.

Run this script from the NEWHOPE repository root, or pass --repo.
Raw data are deleted only after NEWHOPE returns success for a night.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

SURVEY_NIGHTS = [
    ("2025A-599150", "2025-05-07"),
    ("2025A-599150", "2025-05-08"),
    ("2025A-599150", "2025-05-09"),
    ("2025A-599150", "2025-05-10"),
    ("2025A-599150", "2025-05-11"),
    ("2025A-599150", "2025-05-12"),
    ("2025A-599150", "2025-05-13"),
    ("2025B-584787", "2026-05-06"),
    ("2025B-584787", "2026-05-07"),
    ("2025B-584787", "2026-05-26"),
    ("2025B-584787", "2026-05-27"),
    ("2025B-584787", "2026-05-28"),
    ("2025B-584787", "2026-05-29"),
    ("2025B-584787", "2026-06-26"),
    ("2025B-584787", "2026-06-27"),
    ("2025B-584787", "2026-06-29"),
    ("2025B-584787", "2026-06-30"),
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and reduce all listed NEWHOPE survey nights."
    )
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent,
                        help="NEWHOPE repository root (default: script's parent)")
    parser.add_argument("--base-dir", type=Path, default=Path("data"),
                        help="Data root for per-proposal/night folders")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"),
                        help="NEWHOPE YAML config path")
    parser.add_argument("--workers", type=int, default=1,
                        help="Worker count; 1 is a conservative memory setting")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Frame batch size; 1 is recommended for initial runs")
    parser.add_argument("--keep-raw", action="store_true",
                        help="Keep raw files after successful reduction")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print planned commands without running them")
    parser.add_argument("--stop-on-error", action="store_true",
                        help="Stop at first failed night (default: continue)")
    args = parser.parse_args()

    repo = args.repo.expanduser().resolve()
    base_dir = args.base_dir.expanduser()
    if not base_dir.is_absolute():
        base_dir = (repo / base_dir).resolve()
    config = args.config.expanduser()
    if not config.is_absolute():
        config = (repo / config).resolve()

    cli = [sys.executable, "-m", "newhope_pipeline.cli"]
    failures: list[tuple[str, str, int]] = []

    for proposal, night in SURVEY_NIGHTS:
        run_dir = base_dir / f"{proposal}_{night}"
        raw_dir = run_dir / "raw"
        command = cli + [
            "run", "--download",
            "--proposal", proposal,
            "--night", night,
            "--base-dir", str(base_dir),
            "--config-path", str(config),
            "--workers", str(args.workers),
            "--batch-size", str(args.batch_size),
        ]

        print(f"\n{'=' * 72}\nSurvey night: {proposal} / {night}\n{'=' * 72}", flush=True)
        print("Command:", " ".join(command), flush=True)
        if args.dry_run:
            continue

        completed = subprocess.run(command, cwd=repo)
        if completed.returncode != 0:
            print(f"FAILED: {proposal} {night} (exit code {completed.returncode})",
                  file=sys.stderr, flush=True)
            failures.append((proposal, night, completed.returncode))
            if args.stop_on_error:
                break
            continue

        print(f"SUCCESS: {proposal} {night}", flush=True)
        if not args.keep_raw:
            if raw_dir.exists():
                shutil.rmtree(raw_dir)
                print(f"Removed raw data: {raw_dir}", flush=True)
            else:
                print(f"No raw directory to remove: {raw_dir}", flush=True)

    print("\nSurvey workflow summary")
    print(f"Scheduled nights: {len(SURVEY_NIGHTS)}")
    print(f"Failed nights: {len(failures)}")
    for proposal, night, code in failures:
        print(f"  {proposal} {night}: exit code {code}")
    print(f"Data root: {base_dir}")
    print("Reduced products are under each night folder's processed/ directory.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
