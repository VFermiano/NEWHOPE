#!/usr/bin/env python3
"""Build a SCAMP reference catalogue (FITS_LDAC) from Gaia DR3.

Gaia sources are downloaded from the ESA Gaia archive (TAP), which does not
depend on the CDS/VizieR servers, and written in the FITS_LDAC layout that
SCAMP reads with ``ASTREF_CATALOG FILE``.

Examples
--------
Field taken from the header stored in a SExtractor LDAC catalogue::

    python gaia_reference.py --from-ldac sources.cat -o gaia_ref.cat --epoch 2026.4

Field given by hand: RA/Dec as "hh:mm:ss dd:mm:ss" or in degrees. Quote the
center, or write --dec=-57:26:36.2, because a bare value starting with "-" is
read as an option::

    python gaia_reference.py --center "11:15:16.23 -57:26:36.2" --radius 12 -o gaia_ref.cat

Offline use, from a Gaia table you already downloaded (same column names as
``gaiadr3.gaia_source``)::

    python gaia_reference.py --from-ldac sources.cat --input-table gaia.fits -o gaia_ref.cat

SCAMP configuration to use the result (use an absolute path for the file,
because the pipeline runs SCAMP from the catalogue's directory)::

    ASTREF_CATALOG     FILE
    ASTREFCAT_NAME     /path/to/gaia_ref.cat
    ASTREFCENT_KEYS    X_WORLD,Y_WORLD
    ASTREFERR_KEYS     ERRA_WORLD,ERRB_WORLD,ERRTHETA_WORLD
    ASTREFPROP_KEYS    PMALPHA_J2000,PMDELTA_J2000
    ASTREFPROPERR_KEYS PMALPHAERR_J2000,PMDELTAERR_J2000
    ASTREFMAG_KEY      MAG
    ASTREFMAGERR_KEY   MAGERR
    ASTREFOBSDATE_KEY  OBSDATE
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

logger = logging.getLogger("gaia_reference")

GAIA_EPOCH = 2016.0  # reference epoch of Gaia DR3 positions (Julian year)
MAS_PER_DEG = 3.6e6
GAIA_TABLE = "gaiadr3.gaia_source"
GAIA_COLUMNS = (
    "source_id",
    "ra",
    "dec",
    "ra_error",
    "dec_error",
    "pmra",
    "pmdec",
    "pmra_error",
    "pmdec_error",
    "phot_g_mean_mag",
    "phot_g_mean_flux_over_error",
    "ruwe",
)


class GaiaReferenceError(RuntimeError):
    """Raised when the reference catalogue cannot be built."""


# --------------------------------------------------------------------------
# Field geometry
# --------------------------------------------------------------------------
def parse_coordinate(ra: str, dec: str) -> SkyCoord:
    """Parse RA/Dec given in degrees, or sexagesimal (RA in hours)."""
    sexagesimal = any(ch in text for text in (ra, dec) for ch in ":hdms ")
    if sexagesimal:
        return SkyCoord(ra, dec, unit=(u.hourangle, u.deg), frame="icrs")
    return SkyCoord(float(ra) * u.deg, float(dec) * u.deg, frame="icrs")


def _header_from_ldac_hdu(hdu: fits.BinTableHDU) -> fits.Header:
    raw = hdu.data["Field Header Card"][0]
    if isinstance(raw, str):
        text = raw
    else:
        text = "".join(str(card).ljust(80)[:80] for card in np.ravel(raw))
    # Trailing blanks are stripped when a FITS string column is read back.
    text = text.ljust(((len(text) + 79) // 80) * 80)
    return fits.Header.fromstring(text, sep="")


def field_from_ldac(path: Path, margin_arcmin: float) -> tuple[SkyCoord, float]:
    """Return (center, radius in degrees) covering all images in an LDAC file.

    The sky position comes from the WCS stored in LDAC_IMHEAD, which is the
    (approximate) WCS of the image before astrometric calibration, so a
    margin is added to the radius.
    """
    corners: list[SkyCoord] = []
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.name.upper() != "LDAC_IMHEAD":
                continue
            header = _header_from_ldac_hdu(hdu)
            nx, ny = header.get("NAXIS1"), header.get("NAXIS2")
            if not nx or not ny:
                continue
            try:
                wcs = WCS(header).celestial
                if not wcs.has_celestial:
                    continue
                xs = [0.5, nx + 0.5, nx + 0.5, 0.5, (nx + 1) / 2]
                ys = [0.5, 0.5, ny + 0.5, ny + 0.5, (ny + 1) / 2]
                ra, dec = wcs.all_pix2world(xs, ys, 1)
            except Exception as exc:  # malformed WCS in one extension
                logger.warning("Ignoring an LDAC_IMHEAD with an unusable WCS: %s", exc)
                continue
            corners.append(SkyCoord(ra * u.deg, dec * u.deg, frame="icrs"))
    if not corners:
        raise GaiaReferenceError(
            f"No usable image WCS (NAXIS1/NAXIS2 + celestial WCS) found in {path}. "
            "Give the field explicitly with --ra, --dec and --radius."
        )
    coords = SkyCoord(
        ra=np.concatenate([c.ra.deg for c in corners]) * u.deg,
        dec=np.concatenate([c.dec.deg for c in corners]) * u.deg,
        frame="icrs",
    )
    x, y, z = coords.cartesian.xyz.value.mean(axis=1)
    center = SkyCoord(
        ra=(np.degrees(np.arctan2(y, x)) % 360.0) * u.deg,
        dec=np.degrees(np.arctan2(z, np.hypot(x, y))) * u.deg,
        frame="icrs",
    )
    radius_deg = float(coords.separation(center).deg.max()) + margin_arcmin / 60.0
    return center, radius_deg


# --------------------------------------------------------------------------
# Gaia access
# --------------------------------------------------------------------------
def query_gaia(
    center: SkyCoord,
    radius_deg: float,
    gmin: float,
    gmax: float,
    ruwe_max: float,
    retries: int = 3,
) -> Table:
    """Cone search of Gaia DR3 in the ESA archive (asynchronous TAP job)."""
    try:
        from astroquery.gaia import Gaia
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise GaiaReferenceError(
            "astroquery is required to query the Gaia archive: "
            "pip install astroquery"
        ) from exc

    Gaia.ROW_LIMIT = -1
    query = (
        f"SELECT {', '.join(GAIA_COLUMNS)} FROM {GAIA_TABLE} "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {center.ra.deg:.8f}, {center.dec.deg:.8f}, {radius_deg:.6f})) "
        f"AND phot_g_mean_mag BETWEEN {gmin} AND {gmax} "
        f"AND pmra IS NOT NULL AND pmdec IS NOT NULL AND ruwe < {ruwe_max}"
    )
    logger.info("ESA Gaia archive query: %s", query)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            job = Gaia.launch_job_async(query, dump_to_file=False)
            return job.get_results()
        except Exception as exc:  # network / server errors vary widely
            last_error = exc
            logger.warning("Gaia query attempt %d/%d failed: %s", attempt, retries, exc)
            time.sleep(5 * attempt)
    raise GaiaReferenceError(
        f"The ESA Gaia archive query failed after {retries} attempts: {last_error}. "
        "Try again later, or pass a table downloaded elsewhere with --input-table."
    )


def _column(table: Table, name: str) -> np.ndarray:
    """Return a table column as a float array with masked values set to NaN."""
    return np.ma.filled(np.ma.asarray(table[name]).astype(float), np.nan)


def select_sources(
    table: Table,
    center: SkyCoord,
    radius_deg: float,
    gmin: float,
    gmax: float,
    ruwe_max: float,
) -> Table:
    """Apply the cone, magnitude, quality and completeness cuts."""
    missing = [name for name in GAIA_COLUMNS if name not in table.colnames and name != "source_id"]
    if missing:
        raise GaiaReferenceError(f"Gaia table lacks required columns: {', '.join(missing)}")
    ra, dec = _column(table, "ra"), _column(table, "dec")
    gmag = _column(table, "phot_g_mean_mag")
    keep = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(gmag)
    keep &= (gmag >= gmin) & (gmag <= gmax)
    for name in ("pmra", "pmdec", "ra_error", "dec_error", "pmra_error", "pmdec_error"):
        keep &= np.isfinite(_column(table, name))
    ruwe = _column(table, "ruwe")
    keep &= np.isfinite(ruwe) & (ruwe < ruwe_max)
    sep = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs").separation(center).deg
    keep &= sep <= radius_deg
    return table[keep]


# --------------------------------------------------------------------------
# FITS_LDAC output
# --------------------------------------------------------------------------
def build_reference_columns(
    table: Table, epoch: float | None, min_error_mas: float
) -> dict[str, tuple[np.ndarray, str, str]]:
    """Convert Gaia columns to SCAMP reference-catalogue columns.

    Returns {name: (values, FITS format, unit)}.

    With ``epoch`` the positions are moved from the Gaia epoch (2016.0) to
    that epoch with the Gaia proper motions, the position errors are inflated
    by the proper-motion errors, and OBSDATE is set to ``epoch`` so that SCAMP
    has nothing left to propagate.
    """
    ra, dec = _column(table, "ra"), _column(table, "dec")
    pmra, pmdec = _column(table, "pmra"), _column(table, "pmdec")
    ra_err, dec_err = _column(table, "ra_error"), _column(table, "dec_error")
    pmra_err, pmdec_err = _column(table, "pmra_error"), _column(table, "pmdec_error")

    obsdate = GAIA_EPOCH
    if epoch is not None:
        dt = epoch - GAIA_EPOCH
        cosd = np.cos(np.radians(dec))
        ra = (ra + pmra * dt / MAS_PER_DEG / cosd) % 360.0
        dec = dec + pmdec * dt / MAS_PER_DEG
        ra_err = np.hypot(ra_err, pmra_err * abs(dt))
        dec_err = np.hypot(dec_err, pmdec_err * abs(dt))
        obsdate = epoch

    ra_err = np.maximum(ra_err, min_error_mas)
    dec_err = np.maximum(dec_err, min_error_mas)
    # Error ellipse with the major axis along RA (theta = 0) or Dec (theta = 90).
    ra_major = ra_err >= dec_err
    erra = np.where(ra_major, ra_err, dec_err) / MAS_PER_DEG
    errb = np.where(ra_major, dec_err, ra_err) / MAS_PER_DEG
    errtheta = np.where(ra_major, 0.0, 90.0)

    gmag = _column(table, "phot_g_mean_mag")
    snr = _column(table, "phot_g_mean_flux_over_error")
    with np.errstate(divide="ignore", invalid="ignore"):
        magerr = np.where(snr > 0, 1.0857 / snr, 0.1)
    n = len(ra)
    return {
        "X_WORLD": (ra, "1D", "deg"),
        "Y_WORLD": (dec, "1D", "deg"),
        "ERRA_WORLD": (erra, "1E", "deg"),
        "ERRB_WORLD": (errb, "1E", "deg"),
        "ERRTHETA_WORLD": (errtheta, "1E", "deg"),
        "MAG": (gmag, "1E", "mag"),
        "MAGERR": (magerr, "1E", "mag"),
        "OBSDATE": (np.full(n, obsdate), "1D", "yr"),
        "PMALPHA_J2000": (pmra, "1E", "mas/yr"),
        "PMDELTA_J2000": (pmdec, "1E", "mas/yr"),
        "PMALPHAERR_J2000": (pmra_err, "1E", "mas/yr"),
        "PMDELTAERR_J2000": (pmdec_err, "1E", "mas/yr"),
        "FLAGS": (np.zeros(n, dtype="i2"), "1I", ""),
    }


def write_ldac(
    columns: dict[str, tuple[np.ndarray, str, str]],
    out_path: Path,
    comments: list[str],
) -> None:
    """Write columns as a FITS_LDAC catalogue (LDAC_IMHEAD + LDAC_OBJECTS)."""
    header = fits.Header()
    header["SIMPLE"] = True
    header["BITPIX"] = -32
    header["NAXIS"] = 2
    header["NAXIS1"] = 1
    header["NAXIS2"] = 1
    for comment in comments:
        header["COMMENT"] = comment[:70]
    text = header.tostring(sep="", endcard=True, padding=False)
    ncards = len(text) // 80
    cards = np.array([[text[i * 80 : (i + 1) * 80] for i in range(ncards)]])
    imhead = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name="Field Header Card",
                format=f"{80 * ncards}A",
                dim=f"(80,{ncards})",
                array=cards,
            )
        ]
    )
    imhead.name = "LDAC_IMHEAD"

    fits_columns = [
        fits.Column(
            name=name,
            format=fmt,
            unit=unit,
            array=np.asarray(
                values,
                dtype={"D": "f8", "E": "f4", "I": "i2"}[fmt[-1]],
            ),
        )
        for name, (values, fmt, unit) in columns.items()
    ]
    objects = fits.BinTableHDU.from_columns(fits_columns)
    objects.name = "LDAC_OBJECTS"
    fits.HDUList([fits.PrimaryHDU(), imhead, objects]).writeto(out_path, overwrite=True)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def make_reference_catalog(
    out_path: Path,
    center: SkyCoord,
    radius_deg: float,
    epoch: float | None = None,
    gmin: float = 10.0,
    gmax: float = 19.0,
    ruwe_max: float = 1.4,
    min_error_mas: float = 1.0,
    input_table: Path | None = None,
) -> int:
    """Build ``out_path`` and return the number of reference sources written."""
    if input_table is not None:
        table = Table.read(input_table)
        logger.info("Read %d sources from %s", len(table), input_table)
    else:
        table = query_gaia(center, radius_deg, gmin, gmax, ruwe_max)
        logger.info("Downloaded %d sources", len(table))
    table = select_sources(table, center, radius_deg, gmin, gmax, ruwe_max)
    if len(table) < 10:
        raise GaiaReferenceError(
            f"Only {len(table)} Gaia sources remain after the cuts "
            f"(G {gmin}-{gmax}, RUWE < {ruwe_max}); widen the magnitude range or the field."
        )
    columns = build_reference_columns(table, epoch, min_error_mas)
    comments = [
        "Gaia DR3 astrometric reference catalogue for SCAMP",
        f"Center {center.ra.deg:.6f} {center.dec.deg:.6f} radius {radius_deg:.4f} deg",
        f"G {gmin}-{gmax} RUWE<{ruwe_max} epoch {columns['OBSDATE'][0][0]:.2f}",
    ]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_ldac(columns, out_path, comments)
    return len(table)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a SCAMP reference catalogue (FITS_LDAC) from Gaia DR3.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-o", "--output", required=True, type=Path, help="output LDAC file")
    field = parser.add_argument_group("field (use --from-ldac, or --center/--radius)")
    field.add_argument("--from-ldac", type=Path, help="SExtractor FITS_LDAC catalogue of the images")
    field.add_argument(
        "--center",
        help='field center "RA Dec": degrees, or hh:mm:ss dd:mm:ss (quote it)',
    )
    field.add_argument("--ra", help="field center RA: degrees, or hh:mm:ss")
    field.add_argument("--dec", help="field center Dec: degrees, or dd:mm:ss (use --dec=-12:34:56)")
    field.add_argument("--radius", type=float, help="search radius in arcmin (with --center or --ra/--dec)")
    field.add_argument(
        "--margin", type=float, default=2.0,
        help="arcmin added to the radius found from --from-ldac, to absorb the error of the initial WCS",
    )
    parser.add_argument(
        "--epoch", type=float,
        help="observation epoch (Julian year, e.g. 2026.4): move Gaia positions to it",
    )
    parser.add_argument("--gmin", type=float, default=10.0, help="brightest G magnitude kept")
    parser.add_argument("--gmax", type=float, default=19.0, help="faintest G magnitude kept")
    parser.add_argument("--ruwe", type=float, default=1.4, help="maximum RUWE")
    parser.add_argument("--min-error", type=float, default=1.0, help="floor on position errors (mas)")
    parser.add_argument("--input-table", type=Path, help="use this Gaia table instead of querying ESA")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    try:
        if args.from_ldac:
            center, radius_deg = field_from_ldac(args.from_ldac, args.margin)
        elif args.radius and (args.center or (args.ra and args.dec)):
            if args.center:
                parts = args.center.replace(",", " ").split()
                if len(parts) != 2:
                    raise GaiaReferenceError('--center must be "RA Dec", for example "168.8 -57.4"')
                args.ra, args.dec = parts
            center = parse_coordinate(args.ra, args.dec)
            radius_deg = args.radius / 60.0
        else:
            raise GaiaReferenceError(
                "Give --from-ldac, or --center (or --ra and --dec) together with --radius."
            )
        logger.info(
            "Field: center %s, radius %.2f arcmin",
            center.to_string("hmsdms", precision=1),
            radius_deg * 60.0,
        )
        count = make_reference_catalog(
            args.output, center, radius_deg, args.epoch, args.gmin, args.gmax,
            args.ruwe, args.min_error, args.input_table,
        )
    except GaiaReferenceError as exc:
        logger.error("%s", exc)
        return 1
    logger.info("Wrote %d reference sources to %s", count, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())