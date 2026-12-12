"""Command-line entry point.

Usage:
    newhope-pipeline download --base-dir /path/to/data --proposal 2025A-599150 --night 2025-05-13
    newhope-pipeline run      --base-dir /path/to/data --proposal 2025A-599150 --night 2025-05-13
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import typer

from .acquisition.noirlab import download_night, save_credentials
from .astrometry.calibrate import AstrometricCalibration, check_astrometry_tools
from .astrometry.stack import ImageStacking, check_stacking_tools
from .config import AcquisitionConfig, PipelineConfig
from .core.exceptions import AcquisitionError
from .core.frame import FrameCollection
from .core.pipeline import Pipeline
from .io.decompress import uncompress_directory
from .photometry.psf_photometry import (
    PSFPhotometryStage,
    check_photometry_tools,
)
from .photometry.vvv_calibration import VVVCalibrationStage
from .reduction.dark import DarkSubtraction
from .reduction.flat import FlatFielding
from .reduction.sky import SkySubtraction

app = typer.Typer()
logger = logging.getLogger(__name__)


FORCE_MESSAGE = "May the Force be with you"
_LOGGING_HANDLERS: list[logging.Handler] = []
_PREVIOUS_ROOT_LEVEL: int | None = None


def _setup_logging(
    verbose: bool = False, log_file: Path | None = None
) -> list[logging.Handler]:
    """Set up consistent console/file logging without accumulating handlers."""
    global _PREVIOUS_ROOT_LEVEL
    _cleanup_logging()

    root = logging.getLogger()
    _PREVIOUS_ROOT_LEVEL = root.level
    level = logging.DEBUG if verbose else logging.INFO
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers: list[logging.Handler] = []

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    handlers.append(console_handler)
    root.addHandler(console_handler)

    if log_file is not None:
        try:
            log_file = Path(log_file)
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        except OSError as exc:
            _cleanup_logging(handlers)
            raise typer.BadParameter(
                f"cannot create log file {log_file}: {exc}"
            ) from exc
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)
        root.addHandler(file_handler)

    root.setLevel(level)
    _LOGGING_HANDLERS.extend(handlers)
    return handlers


def _cleanup_logging(handlers: Iterable[logging.Handler] | None = None) -> None:
    """Remove and close handlers installed by this CLI."""
    global _PREVIOUS_ROOT_LEVEL
    root = logging.getLogger()
    to_close = list(handlers) if handlers is not None else list(_LOGGING_HANDLERS)
    for handler in to_close:
        root.removeHandler(handler)
        handler.flush()
        handler.close()
        if handler in _LOGGING_HANDLERS:
            _LOGGING_HANDLERS.remove(handler)
    if not _LOGGING_HANDLERS and _PREVIOUS_ROOT_LEVEL is not None:
        root.setLevel(_PREVIOUS_ROOT_LEVEL)
        _PREVIOUS_ROOT_LEVEL = None


def _force_message() -> None:
    """NEWHOPE gimmick: greet every task with a Star Wars blessing."""
    typer.secho(f"\n  ✦  {FORCE_MESSAGE}  ✦\n", fg=typer.colors.YELLOW, bold=True)


def _resolve_target(
    config: PipelineConfig, proposal: str | None, night: str | None, config_path: Path
) -> tuple[str, str]:
    """CLI values win; fall back to the config's `acquisition:` section."""
    acq = config.acquisition
    proposal = proposal or (acq.proposal if acq else None)
    night = night or (acq.night if acq else None)
    if not proposal or not night:
        raise typer.BadParameter(
            f"proposal and night are required (pass --proposal/--night or set them in {config_path})."
        )
    return proposal, night


def _remove_legacy_stage_images(
    processed_dir: Path, frames: FrameCollection, successful_frame_ids: set[str]
) -> None:
    """Remove superseded per-stage MEFs for exposures with successful stacks."""
    legacy_stage_dirs = (
        "dark_subtraction",
        "flat_fielding",
        "sky_subtraction",
        "astrometric_calibration",
    )
    removed = 0
    for frame in frames:
        if frame.frame_id not in successful_frame_ids:
            continue
        for stage_name in legacy_stage_dirs:
            product = Path(processed_dir) / stage_name / frame.path.name
            try:
                if product.is_file():
                    product.unlink()
                    product.with_suffix(product.suffix + ".astrometry.json").unlink(
                        missing_ok=True
                    )
                    removed += 1
            except OSError:
                logger.exception("Could not remove superseded intermediate %s", product)
    if removed:
        logger.info("Removed %d superseded per-stage MEF copy/copies", removed)


@app.command()
def download(
    night: str = typer.Option(None, "--night", help="Observing night, YYYY-MM-DD"),
    proposal: str = typer.Option(
        None, "--proposal", help="Proposal ID, e.g. 2025A-599150"
    ),
    base_dir: Path = typer.Option(
        None,
        "--base-dir",
        help="Parent directory; a <proposal>_<night>/ run folder is created inside it",
    ),
    config_path: Path = typer.Option(Path("configs/default.yaml")),
    dry_run: bool = typer.Option(False, help="List matches without downloading"),
    object_name: str | None = typer.Option(
        None,
        "--object-name",
        help="Only download science frames whose OBJECT header matches this name",
    ),
    calibrations_only: bool = typer.Option(
        False,
        "--calibrations-only",
        help="Download only same-night dark and dflat calibration frames",
    ),
    set_credentials: bool = typer.Option(
        False,
        "--set-credentials",
        help="Store your NOIRLab email/password locally and exit",
    ),
) -> None:
    """Download raw science + calibration frames from the NOIRLab archive.

    Files are saved to <base-dir>/<proposal>_<night>/raw/, which is created
    if it doesn't exist. Pass the same --base-dir/--proposal/--night to
    `run` and it will keep working inside that same run directory. Use
    --object-name to filter science frames by their OBJECT header, or
    --calibrations-only to fetch only dark/dflat frames for that night.
    """
    handlers = _setup_logging()
    try:
        _force_message()

        if set_credentials:
            save_credentials()
            return

        config = PipelineConfig.from_yaml(config_path)
        proposal, night = _resolve_target(config, proposal, night, config_path)

        acquisition_base = config.acquisition or AcquisitionConfig()
        if (calibrations_only or acquisition_base.calibrations_only) and (
            object_name or acquisition_base.object_name
        ):
            raise typer.BadParameter(
                "--calibrations-only cannot be combined with an object-name filter."
            )
        acquisition = acquisition_base.model_copy(
            update={
                "proposal": proposal,
                "night": night,
                "object_name": (
                    object_name.strip() or None
                    if object_name is not None
                    else acquisition_base.object_name
                ),
                "calibrations_only": calibrations_only or acquisition_base.calibrations_only,
            }
        )
        paths = config.resolve_paths(
            proposal, night, base_dir=base_dir, create=not dry_run
        )
        logger.info(
            "Starting download: proposal=%s, night=%s, output_dir=%s, dry_run=%s",
            proposal,
            night,
            paths.raw_dir,
            dry_run,
        )
        typer.echo(f"Run directory: {paths.run_dir}")

        try:
            result = download_night(acquisition, outdir=paths.raw_dir, dry_run=dry_run)
        except AcquisitionError as exc:
            logger.exception(
                "NOIRLab download failed for proposal=%s night=%s", proposal, night
            )
            typer.echo(f"Download failed: {exc}", err=True)
            raise typer.Exit(code=1) from exc

        if not dry_run:
            logger.info(
                "Download complete: downloaded/verified=%d, failed=%d, matched=%d",
                result.downloaded,
                result.failed,
                result.total_found,
            )
            typer.echo(
                f"Done. {result.downloaded} downloaded/verified, {result.failed} failed "
                f"(of {result.total_found} matched)."
            )
    finally:
        _cleanup_logging(handlers)


@app.command()
def run(
    night: str = typer.Option(None, "--night", help="Observing night, YYYY-MM-DD"),
    proposal: str = typer.Option(
        None, "--proposal", help="Proposal ID, e.g. 2025A-599150"
    ),
    base_dir: Path = typer.Option(
        None,
        "--base-dir",
        help="Parent directory containing the <proposal>_<night>/ run folder",
    ),
    config_path: Path = typer.Option(Path("configs/default.yaml")),
    download_first: bool = typer.Option(
        False, "--download", help="Run the NOIRLab download step before processing"
    ),
    delete_compressed: bool = typer.Option(
        False,
        "--delete-compressed",
        help="Delete each .fits.fz after it has been uncompressed (default: keep it)",
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Enable DEBUG logging (default: INFO)"
    ),
    log_file: Path | None = typer.Option(
        None,
        "--log-file",
        help="Log file path (default: <run directory>/pipeline.log)",
    ),
    batch_size: int | None = typer.Option(
        None,
        "--batch-size",
        min=1,
        help="Maximum number of frame tasks in flight (default: config batch_size)",
    ),
    workers: int | None = typer.Option(
        None,
        "--workers",
        min=1,
        help="Worker processes / sky threads (default: config n_workers)",
    ),
) -> None:
    """Run the reduction inside <base-dir>/<proposal>_<night>/.

    Reads from `raw/`, writes to `processed/`, and keeps the resume manifest
    in the same run directory. INFO logs report phase and frame progress;
    pass `--verbose`/`-v` for DEBUG details. Logs go to `<run>/pipeline.log`
    unless `--log-file PATH` is supplied. `--batch-size` bounds submitted
    frame tasks; its conservative default is 1.
    """
    _force_message()

    config = PipelineConfig.from_yaml(config_path)
    worker_count = workers if workers is not None else config.n_workers
    selected_batch_size = batch_size if batch_size is not None else config.batch_size
    proposal, night = _resolve_target(config, proposal, night, config_path)
    paths = config.resolve_paths(proposal, night, base_dir=base_dir, create=True)
    selected_log_file = log_file or paths.run_dir / "pipeline.log"
    handlers = _setup_logging(verbose=verbose, log_file=selected_log_file)
    try:
        typer.echo(f"Run directory: {paths.run_dir}")
        logger.info(
            "Starting run: proposal=%s, night=%s, run_dir=%s, input_dir=%s, output_dir=%s, batch_size=%d, workers=%d",
            proposal,
            night,
            paths.run_dir,
            paths.raw_dir,
            paths.output_dir,
            selected_batch_size,
            worker_count,
        )
        logger.info("Persistent log file: %s", selected_log_file)

        # Verify every external executable/configuration before download,
        # decompression, or reduction work begins.
        check_astrometry_tools(config.astrometry)
        check_stacking_tools(config.stacking)
        if config.photometry.enabled:
            check_photometry_tools(config.photometry, config.astrometry)

        if download_first:
            acquisition = (config.acquisition or AcquisitionConfig()).model_copy(
                update={"proposal": proposal, "night": night}
            )
            logger.info("Starting NOIRLab download into %s", paths.raw_dir)
            try:
                download_result = download_night(acquisition, outdir=paths.raw_dir)
            except AcquisitionError as exc:
                logger.exception(
                    "NOIRLab download failed for proposal=%s night=%s", proposal, night
                )
                typer.echo(f"Download failed: {exc}", err=True)
                raise typer.Exit(code=1) from exc
            logger.info(
                "NOIRLab download complete: downloaded/verified=%d, failed=%d, matched=%d",
                download_result.downloaded,
                download_result.failed,
                download_result.total_found,
            )

        logger.info(
            "Starting FITS decompression in %s with batch_size=%d, workers=%d",
            paths.raw_dir,
            selected_batch_size,
            worker_count,
        )
        decompressed = uncompress_directory(
            paths.raw_dir,
            n_workers=worker_count,
            batch_size=selected_batch_size,
            delete_original=delete_compressed,
        )
        logger.info(
            "FITS decompression complete: found=%d, decompressed=%d, skipped=%d, failed=%d",
            decompressed.found,
            decompressed.decompressed,
            decompressed.skipped,
            len(decompressed.failed),
        )
        if decompressed.failed:
            names = ", ".join(p.name for p, _ in decompressed.failed)
            logger.error("FITS decompression failed for: %s", names)
            typer.echo(f"Could not uncompress: {names}", err=True)
            raise typer.Exit(code=1)

        frames = FrameCollection.from_directory(
            paths.raw_dir, expected_extensions=config.n_extensions
        )
        logger.info(
            "FITS discovery complete: %d frame reference(s) from %s",
            len(frames),
            paths.raw_dir,
        )
        if len(frames) == 0:
            logger.error("No FITS frames found in %s", paths.raw_dir)
            raise typer.BadParameter(
                f"No FITS files in {paths.raw_dir}. Run `download` first or use --download."
            )

        dark_frames = frames.by_obstype("dark")
        flat_frames = frames.by_obstype("dflat")
        science_frames = frames.by_predicate(
            lambda frame: frame.obstype not in {"dark", "dflat"}
        )
        logger.info(
            "Classified FITS frames by OBSTYPE: science=%d, dark=%d, dflat=%d",
            len(science_frames),
            len(dark_frames),
            len(flat_frames),
        )
        if len(science_frames) == 0:
            raise typer.BadParameter(
                f"No science FITS frames found in {paths.raw_dir}."
            )

        reduction = config.reduction_for(paths)
        stages = [
            DarkSubtraction(
                reduction,
                n_workers=worker_count,
                batch_size=selected_batch_size,
                calibration_frames=dark_frames,
            ),
            FlatFielding(
                reduction,
                n_workers=worker_count,
                batch_size=selected_batch_size,
                calibration_frames=flat_frames,
            ),
            SkySubtraction(
                reduction, n_workers=worker_count, batch_size=selected_batch_size
            ),
            AstrometricCalibration(
                config.astrometry,
                n_workers=worker_count,
                batch_size=selected_batch_size,
            ),
        ]
        if config.photometry.enabled:
            stages.extend(
                [
                    PSFPhotometryStage(
                        config.photometry,
                        config.astrometry,
                        n_workers=worker_count,
                        batch_size=selected_batch_size,
                    ),
                    VVVCalibrationStage(
                        config.photometry,
                        input_catalog_dir=paths.output_dir
                        / "psf_photometry"
                        / "catalogs",
                        n_workers=worker_count,
                        batch_size=selected_batch_size,
                    ),
                ]
            )
        stages.append(
            ImageStacking(
                config.stacking, n_workers=worker_count, batch_size=selected_batch_size
            )
        )
        for stage in stages:
            if stage.name == "stacking":
                stage.output_dir = paths.output_dir / stage.name
                stage.cleanup_input_dir = paths.output_dir
            elif stage.name in {"psf_photometry", "vvv_calibration"}:
                # Catalogs remain grouped by stage; these stages pass the MEF
                # through without writing another image copy.
                stage.output_dir = paths.output_dir / stage.name
            else:
                # Reduction and astrometry replace the previous working MEF
                # atomically, keeping one persistent processed image set.
                stage.output_dir = paths.output_dir
        logger.info(
            "Working MEFs are stored in %s; stack products and stage artifacts use subdirectories; frame batch size=%d, worker count=%d",
            paths.output_dir,
            selected_batch_size,
            worker_count,
        )

        pipeline = Pipeline(stages, manifest_path=paths.manifest_path)
        result = pipeline.run(science_frames)
        _remove_legacy_stage_images(
            paths.output_dir,
            science_frames,
            {frame.frame_id for frame in result},
        )
        n_failed = len(science_frames) - len(result)
        logger.info(
            "Run summary: successful=%d/%d, failed=%d, manifest=%s, outputs=%s",
            len(result),
            len(science_frames),
            n_failed,
            paths.manifest_path,
            paths.output_dir,
        )
        typer.echo(f"Done. {len(result)} of {len(frames)} frames processed.")
        if n_failed:
            typer.echo(
                f"{n_failed} frame(s) failed; see {paths.manifest_path} for the per-stage errors.",
                err=True,
            )
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception:
        logger.exception("Run failed for proposal=%s night=%s", proposal, night)
        raise
    finally:
        _cleanup_logging(handlers)


@app.command()
def stack(
    night: str = typer.Option(None, "--night", help="Observing night, YYYY-MM-DD"),
    proposal: str = typer.Option(
        None, "--proposal", help="Proposal ID, e.g. 2025A-599150"
    ),
    base_dir: Path = typer.Option(
        None,
        "--base-dir",
        help="Parent directory containing the <proposal>_<night>/ run folder",
    ),
    config_path: Path = typer.Option(Path("configs/default.yaml")),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable DEBUG logging"),
    log_file: Path | None = typer.Option(None, "--log-file", help="Log file path"),
    batch_size: int | None = typer.Option(
        None, "--batch-size", min=1, help="Maximum number of detector groups in flight"
    ),
    workers: int | None = typer.Option(
        None, "--workers", min=1, help="Worker processes (default: config n_workers)"
    ),
) -> None:
    """Astrometrically calibrate and stack completed sky-subtraction products.

    This command reads the current working MEFs in processed/ and does not
    rerun dark subtraction, flat fielding, or sky subtraction.
    """
    _force_message()
    config = PipelineConfig.from_yaml(config_path)
    worker_count = workers if workers is not None else config.n_workers
    selected_batch_size = batch_size if batch_size is not None else config.batch_size
    proposal, night = _resolve_target(config, proposal, night, config_path)
    paths = config.resolve_paths(proposal, night, base_dir=base_dir, create=True)
    selected_log_file = log_file or paths.run_dir / "pipeline.log"
    handlers = _setup_logging(verbose=verbose, log_file=selected_log_file)
    try:
        check_astrometry_tools(config.astrometry)
        check_stacking_tools(config.stacking)
        input_dir = paths.output_dir
        if not input_dir.is_dir():
            raise typer.BadParameter(
                f"Processed working images were not found in {input_dir}. Run `newhope-pipeline run` first."
            )
        frames = FrameCollection.from_directory(
            input_dir, expected_extensions=config.n_extensions
        )
        if not frames:
            raise typer.BadParameter(f"No FITS products found in {input_dir}.")
        logger.info(
            "Standalone stack started: proposal=%s, night=%s, input=%s, frames=%d, workers=%d, batch_size=%d",
            proposal,
            night,
            input_dir,
            len(frames),
            worker_count,
            selected_batch_size,
        )
        stages = [
            AstrometricCalibration(
                config.astrometry,
                n_workers=worker_count,
                batch_size=selected_batch_size,
            ),
            ImageStacking(
                config.stacking,
                n_workers=worker_count,
                batch_size=selected_batch_size,
            ),
        ]
        stages[0].output_dir = paths.output_dir
        stages[1].output_dir = paths.output_dir / stages[1].name
        stages[1].cleanup_input_dir = paths.output_dir
        result = Pipeline(stages, manifest_path=paths.manifest_path).run(frames)
        _remove_legacy_stage_images(
            paths.output_dir, frames, {frame.frame_id for frame in result}
        )
        failed = len(frames) - len(result)
        typer.echo(
            f"Stacking complete: {len(result)}/{len(frames)} frames included in valid detector stacks."
        )
        if failed:
            typer.echo(
                f"{failed} frame(s) failed astrometry or stacking; see {paths.manifest_path} and "
                f"{paths.output_dir / 'stacking' / 'stack_manifest.json'}.",
                err=True,
            )
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception:
        logger.exception(
            "Standalone stack failed for proposal=%s night=%s", proposal, night
        )
        raise
    finally:
        _cleanup_logging(handlers)


@app.command()
def photometry(
    night: str = typer.Option(None, "--night", help="Observing night, YYYY-MM-DD"),
    proposal: str = typer.Option(
        None, "--proposal", help="Proposal ID, e.g. 2025A-599150"
    ),
    base_dir: Path = typer.Option(
        None,
        "--base-dir",
        help="Parent directory containing the <proposal>_<night>/ run folder",
    ),
    config_path: Path = typer.Option(Path("configs/default.yaml")),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable DEBUG logging"),
    log_file: Path | None = typer.Option(None, "--log-file", help="Log file path"),
    batch_size: int | None = typer.Option(
        None, "--batch-size", min=1, help="Maximum number of frame tasks in flight"
    ),
    workers: int | None = typer.Option(
        None, "--workers", min=1, help="Worker processes (default: config n_workers)"
    ),
) -> None:
    """Run photometry before successful stacking removes the astrometric MEFs.

    To include photometry in a complete run, enable it in the configuration so
    the catalogs are written before stacking.
    """
    _force_message()
    config = PipelineConfig.from_yaml(config_path)
    worker_count = workers if workers is not None else config.n_workers
    selected_batch_size = batch_size if batch_size is not None else config.batch_size
    proposal, night = _resolve_target(config, proposal, night, config_path)
    paths = config.resolve_paths(proposal, night, base_dir=base_dir, create=True)
    selected_log_file = log_file or paths.run_dir / "pipeline.log"
    handlers = _setup_logging(verbose=verbose, log_file=selected_log_file)
    try:
        check_photometry_tools(config.photometry, config.astrometry)
        input_dir = paths.output_dir
        if not input_dir.is_dir():
            raise typer.BadParameter(
                f"Astrometric working MEFs were not found in {input_dir}. Enable photometry during `run` "
                "to process them before successful stacking removes them."
            )
        frames = FrameCollection.from_directory(
            input_dir, expected_extensions=config.n_extensions
        )
        if not frames:
            raise typer.BadParameter(f"No FITS products found in {input_dir}.")
        uncalibrated = [
            frame.path.name
            for frame in frames
            if str(frame.header.get("ASTROMET", "")).strip().casefold()
            not in {"true", "t", "yes", "y", "1"}
        ]
        if uncalibrated:
            raise typer.BadParameter(
                "Photometry requires SCAMP-calibrated astrometric products; "
                f"ASTROMET=True is missing from: {', '.join(uncalibrated[:5])}"
            )

        logger.info(
            "Starting photometry: proposal=%s, night=%s, input=%s, frames=%d, workers=%d, batch_size=%d",
            proposal,
            night,
            input_dir,
            len(frames),
            worker_count,
            selected_batch_size,
        )
        psf_stage = PSFPhotometryStage(
            config.photometry,
            config.astrometry,
            n_workers=worker_count,
            batch_size=selected_batch_size,
        )
        calibration_stage = VVVCalibrationStage(
            config.photometry,
            input_catalog_dir=paths.output_dir / "psf_photometry" / "catalogs",
            n_workers=worker_count,
            batch_size=selected_batch_size,
        )
        psf_stage.output_dir = paths.output_dir / psf_stage.name
        calibration_stage.output_dir = paths.output_dir / calibration_stage.name
        result = Pipeline(
            [psf_stage, calibration_stage], manifest_path=paths.manifest_path
        ).run(frames)
        failed = len(frames) - len(result)
        typer.echo(
            f"Photometry complete: {len(result)}/{len(frames)} frame(s); "
            f"catalogs are in {paths.output_dir / 'vvv_calibration' / 'catalogs'}."
        )
        if failed:
            typer.echo(
                f"{failed} frame(s) failed; see {paths.manifest_path} for details.",
                err=True,
            )
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception:
        logger.exception(
            "Photometry failed for proposal=%s night=%s", proposal, night
        )
        raise
    finally:
        _cleanup_logging(handlers)


if __name__ == "__main__":
    app()
