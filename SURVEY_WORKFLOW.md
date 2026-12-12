# NEWHOPE multi-night survey workflow

`run_survey.py` automates all listed RENEW survey nights. For each proposal/night it
runs the existing `newhope-pipeline run --download` command, which downloads archive
files and performs the pipeline's normal reduction and stacking.

## Setup

From the NEWHOPE repository root, activate the environment in which NEWHOPE and its
external tools (SExtractor, SCAMP, SWarp, etc.) are installed. Confirm NOIRLab archive
credentials are configured. If needed, run:

```bash
newhope-pipeline download --set-credentials
```

Check `configs/default.yaml` before starting. In particular, make sure the instrument,
telescope, reduction settings, and any optional photometry/reference-catalog settings
match the survey.

## Recommended first run: dry run

```bash
python run_survey.py --dry-run
```

## Run the complete survey

```bash
python run_survey.py --base-dir /Volumes/your_disk/RENEW/data --workers 1 --batch-size 1
```

The script processes each night sequentially. A successful night has its `raw/` folder
removed by default; failed nights retain their raw files for inspection or retry.
It continues to later nights after a failure and returns a nonzero exit code if any
night failed.

To retain raw files:

```bash
python run_survey.py --base-dir /Volumes/your_disk/RENEW/data --keep-raw
```

To stop at the first failed night:

```bash
python run_survey.py --base-dir /Volumes/your_disk/RENEW/data --stop-on-error
```

## Directory layout

```text
data/
  2025A-599150_2025-05-07/
    processed/       # final reduced / stacked images and configured products
    pipeline_state.json
    pipeline.log
  2025A-599150_2025-05-08/
    ...
  2025B-584787_2026-05-06/
    ...
```

Raw files are deleted only after the NEWHOPE command finishes successfully. The
per-night manifest and log remain. Existing NEWHOPE cache/state handling makes reruns
possible, but if raw files have already been deleted, a rerun may need to download
them again to reconstruct missing inputs.

**Important:** this workflow considers the CLI's successful exit status as success.
Inspect the per-night `pipeline.log` and verify the stacked products before relying on
raw deletion for archival data. For an initial production run, use `--keep-raw` until
you have validated the reduction quality and output products.
