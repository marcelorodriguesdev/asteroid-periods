"""Access ALCDEF through its public web search and download forms."""

import hashlib
import html
import logging
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import requests

from src.http import request

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SessionEntry:
    """One lightcurve block as listed on an ALCDEF object page."""

    date: date
    filter: str
    magband: str


@dataclass(frozen=True)
class ObjectListing:
    """Object page content needed to decide on and request a download."""

    number: int
    name: str
    block_ids: list[str]
    sessions: list[SessionEntry]


def parse_search_results(page: str) -> list[tuple[int, str]]:
    """Return the objects offered by a search result page.

    A number search also matches designations containing the digits, so the
    number column of each row is needed to pick the right object. Objects in
    the ``doLCDBOnly`` table have no ALCDEF photometry and are ignored.

    Parameters
    ----------
    page : str
        HTML of the search result.

    Returns
    -------
    list of tuple
        ``(number, name)``; the name is the ``selectedObject`` form value.
    """
    forms = re.findall(r"<form\b.*?</form>", page, flags=re.DOTALL)
    found = [
        match
        for form in forms
        if "doLCDBOnly" not in form
        for match in re.findall(
            r"""name=['"]selectedObject['"] value="([^"]*)"\s*/></td>"""
            r"""<td[^>]*><font[^>]*>(\d+)</font>""",
            form,
        )
    ]
    known = "No matches found" in page or "doLCDBOnly" in page
    if not found and not known:
        raise ValueError("Unrecognised ALCDEF search result page")
    return [(int(number), html.unescape(name)) for name, number in found]


def parse_listing(page: str, number: int, name: str) -> ObjectListing:
    """Extract download ids and session summaries from an object page.

    Parameters
    ----------
    page : str
        HTML of the object page.
    number : int
        Expected asteroid number.
    name : str
        Object name used in the request.

    Returns
    -------
    ObjectListing
        Block ids and (UT date, filter, magnitude band) per session.
    """
    match = re.search(r"name='ObjNum' value='(\d+)'", page)
    if not match or int(match.group(1)) != number:
        raise ValueError(f"ALCDEF page for {name!r} is not object {number}")
    ids = re.findall(r"name=lightcurves\[\] value='(\d+)'", page)
    entries = re.findall(
        r's:11:"SessionDate";s:10:"([\d-]{10})";'
        r's:6:"Filter";s:\d+:"([^"]*)";'
        r's:7:"MagBand";s:\d+:"([^"]*)";',
        page,
    )
    if not ids or len(ids) != len(entries):
        raise ValueError(
            f"Unexpected ALCDEF page layout for {number}: "
            f"{len(ids)} ids, {len(entries)} sessions"
        )
    sessions = [
        SessionEntry(date.fromisoformat(day), filt, band) for day, filt, band in entries
    ]
    return ObjectListing(number, name, ids, sessions)


def listing_signature(listing: ObjectListing) -> str:
    """Hash the session list so that new or removed data can be detected.

    Parameters
    ----------
    listing : ObjectListing
        Parsed object page.

    Returns
    -------
    str
        SHA-256 hex digest, independent of page order.
    """
    rows = sorted(f"{s.date}|{s.filter}|{s.magband}" for s in listing.sessions)
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def fetch_listing(
    session: requests.Session, number: int, config: dict[str, Any], log_path: Path
) -> ObjectListing | None:
    """Search ALCDEF for an asteroid number and read its object page.

    Parameters
    ----------
    session : requests.Session
        Session that keeps the site cookie for the later download.
    number : int
        Asteroid number.
    config : dict
        Full configuration.
    log_path : Path
        Access log CSV.

    Returns
    -------
    ObjectListing or None
        None when ALCDEF lists no object with this number.
    """
    url = config["sources"]["alcdef_search_url"]
    search = [
        ("findValue", str(number)),
        ("WholeWord", "TRUE"),
        ("findObjects", "Submit"),
    ]
    page = request(
        session,
        url,
        f"search for object {number}",
        log_path,
        config["download"],
        search,
    ).text
    names = [name for found, name in parse_search_results(page) if found == number]
    if not names:
        return None
    if len(names) > 1:
        raise ValueError(f"Search for {number} returned several objects: {names}")
    show = [("selectedObject", names[0]), ("doSearch2", "Display")]
    page = request(
        session,
        url,
        f"session list of object {number}",
        log_path,
        config["download"],
        show,
    ).text
    return parse_listing(page, number, names[0])


def download_object(
    session: requests.Session,
    listing: ObjectListing,
    raw_dir: Path,
    config: dict[str, Any],
    log_path: Path,
) -> list[Path]:
    """Download every lightcurve block of the object shown last.

    Existing files are never overwritten: each content version gets its own
    directory, named after the listing signature.

    Parameters
    ----------
    session : requests.Session
        Session used for ``fetch_listing`` of the same object.
    listing : ObjectListing
        Result of ``fetch_listing``.
    raw_dir : Path
        Root of the raw data directory.
    config : dict
        Full configuration.
    log_path : Path
        Access log CSV.

    Returns
    -------
    list of Path
        ALCDEF text files for this listing.
    """
    folder = raw_dir / "alcdef" / str(listing.number)
    folder = folder / listing_signature(listing)[:12]
    size = config["download"]["sessions_per_request"]
    ids = listing.block_ids
    paths = []
    for part, start in enumerate(range(0, len(ids), size)):
        path = folder / f"ALCDEF_{listing.number}_part{part:02d}.txt"
        paths.append(path)
        if path.exists():
            continue
        form = [
            ("SearchNumber", str(listing.number)),
            ("SearchName", listing.name),
            ("saveLC", "Download"),
        ]
        form += [("lightcurves[]", block) for block in ids[start : start + size]]
        response = request(
            session,
            config["sources"]["alcdef_search_url"],
            f"ALCDEF file for object {listing.number}, part {part}",
            log_path,
            config["download"],
            form,
        )
        if "STARTMETADATA" not in response.text:
            raise ValueError(f"Download for {listing.number} is not an ALCDEF file")
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    return paths
