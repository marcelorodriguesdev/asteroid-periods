"""Parser for the ALCDEF text format (ALCDEF standard v2.3.0)."""

import logging
import re
from pathlib import Path

import pandas as pd
from astropy.time import Time

logger = logging.getLogger(__name__)

# Keywords of the standard, section 2, plus keywords the site adds to downloads
# and deprecated ones that legacy files may still carry.
KNOWN_KEYWORDS = frozenset(
    """BIBCODE CIBAND CICORRECTION CITARGET COMMENT CONTACTINFO CONTACTNAME
    DELIMITER DETECTOR DIFFERMAGS DIFFZEROMAG EQUINOX EPOCH EXPJD EXPOSURE
    FACILITY FILTER LTCAPP LTCDAYS LTCTYPE MAGADJUST MAGBAND MPCCODE MPCDESIG
    OBJECTDEC OBJECTNAME OBJECTNUMBER OBJECTRA OBSERVERS OBSLATITUDE
    OBSLONGITUDE PABB PABL PHASE PUBLICATION REDUCEDMAGS REVISEDDATA
    SESSIONDATE SESSIONTIME STANDARD SUBMITPDS TELESCOPE UCORMAG
    ALLOWSHARING LASTUPDATE LCBLOCKID""".split()
)
_COMP_KEYWORD = re.compile(r"COMP(CI|CIBAND|DEC|MAG|MAGBAND|NAME|RA)\d+$")
_REQUIRED = ("OBJECTNUMBER", "OBJECTNAME", "SESSIONDATE", "SESSIONTIME", "FILTER")
_DELIMITERS = {"PIPE": "|", "SEMIC": ";", "TAB": "\t"}

POINT_COLUMNS = [
    "object_number",
    "object_name",
    "session_date",
    "session_time",
    "session_jd",
    "jd",
    "mag",
    "mag_err",
    "filter",
    "magband",
    "observer_code",
    "ltc_app",
    "ltc_days",
    "exp_jd",
    "exposure_seconds",
    "session_id",
    "source_file",
]


def _split_data(value: str, delimiter: str, where: str) -> tuple[float, float, float]:
    fields = [field.strip() for field in value.split(delimiter)]
    try:
        jd, mag = float(fields[0]), float(fields[1])
        has_error = len(fields) > 2 and fields[2] != ""
        error = float(fields[2]) if has_error else float("nan")
    except (IndexError, ValueError) as exc:
        raise ValueError(f"{where}: bad DATA line {value!r}") from exc
    return jd, mag, error


def _block_rows(
    meta: dict[str, str], data: list[str], name: str, block: int
) -> list[dict]:
    where = f"{name} block {block}"
    missing = [key for key in _REQUIRED if key not in meta]
    if missing:
        raise ValueError(f"{where}: missing keywords {missing}")
    delimiter = _DELIMITERS.get(meta.get("DELIMITER", "PIPE").upper())
    if delimiter is None:
        raise ValueError(f"{where}: unknown DELIMITER {meta['DELIMITER']!r}")
    stamp = f"{meta['SESSIONDATE']}T{meta['SESSIONTIME']}"
    shared = {
        "object_number": int(meta["OBJECTNUMBER"]),
        "object_name": meta["OBJECTNAME"],
        "session_date": meta["SESSIONDATE"],
        "session_time": meta["SESSIONTIME"],
        "session_jd": Time(stamp, format="isot", scale="utc").jd,
        "filter": meta["FILTER"],
        "magband": meta.get("MAGBAND", ""),
        "observer_code": meta.get("MPCCODE", ""),
        "ltc_app": meta.get("LTCAPP", "NONE").upper() or "NONE",
        "ltc_days": float(meta.get("LTCDAYS") or 0.0),
        "exp_jd": meta.get("EXPJD", "MID").upper() or "MID",
        "exposure_seconds": float(meta.get("EXPOSURE") or 0.0),
        "session_id": f"{name}#{block}",
        "source_file": name,
    }
    rows = []
    for value in data:
        jd, mag, error = _split_data(value, delimiter, where)
        rows.append(shared | {"jd": jd, "mag": mag, "mag_err": error})
    return rows


def parse_text(text: str, name: str) -> pd.DataFrame:
    """Parse the content of one ALCDEF file.

    Parameters
    ----------
    text : str
        File content.
    name : str
        File name recorded with every point.

    Returns
    -------
    pandas.DataFrame
        One row per DATA line; ``jd`` in days as written in the file,
        ``mag`` and ``mag_err`` in magnitudes.

    Raises
    ------
    ValueError
        On unknown keywords or broken block structure.
    """
    rows: list[dict] = []
    meta: dict[str, str] = {}
    data: list[str] = []
    state, block = "outside", 0
    for number, raw in enumerate(text.lstrip("\ufeff").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        key, _, value = line.partition("=")
        where = f"{name} line {number}"
        if key == "STARTMETADATA" and state == "outside":
            state, meta, data, block = "meta", {}, [], block + 1
        elif key == "ENDMETADATA" and state == "meta":
            state = "data"
        elif key == "DATA" and state == "data":
            data.append(value)
        elif key == "ENDDATA" and state == "data":
            rows += _block_rows(meta, data, name, block)
            state = "outside"
        elif state == "meta" and (key in KNOWN_KEYWORDS or _COMP_KEYWORD.match(key)):
            meta[key] = value.strip()
        else:
            raise ValueError(f"{where}: unexpected keyword {key!r} ({state})")
    if state != "outside":
        raise ValueError(f"{name}: file ends inside a lightcurve block")
    if not rows:
        raise ValueError(f"{name}: no data found")
    return pd.DataFrame(rows, columns=POINT_COLUMNS)


def parse_files(paths: list[Path]) -> pd.DataFrame:
    """Parse several ALCDEF files into one table.

    Parameters
    ----------
    paths : list of Path
        ALCDEF text files (UTF-8 or Latin-1).

    Returns
    -------
    pandas.DataFrame
        Concatenation of :func:`parse_text` results.
    """
    tables = []
    for path in paths:
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            logger.warning("%s is not UTF-8; decoding as Latin-1", path.name)
            text = raw.decode("latin-1")
        tables.append(parse_text(text, path.name))
    if not tables:
        raise ValueError("No ALCDEF files to parse")
    return pd.concat(tables, ignore_index=True)
