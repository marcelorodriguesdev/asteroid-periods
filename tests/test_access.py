import csv

import pytest

from src import alcdef_web, lcdb
from src.access_log import log_access
from src.http import request
from src.settings import load_config
from tests import fakes


def test_load_config(tmp_path):
    assert load_config()["seed"]
    bad = tmp_path / "bad.yml"
    bad.write_text("- 1\n")
    with pytest.raises(ValueError):
        load_config(bad)


def test_log_access(tmp_path):
    path = tmp_path / "log.csv"
    log_access(path, "u", "e")
    log_access(path, "u", "e", "unverified: offline")
    rows = list(csv.reader(path.open()))
    assert len(rows) == 3
    assert rows[2][3] == "unverified: offline"
    with pytest.raises(ValueError):
        log_access(path, "u", "e", "maybe")


def test_request_logs(tmp_path, config):
    session = fakes.Session("ok")
    log = tmp_path / "log.csv"
    response = request(session, "u", "e", log, config["download"])
    assert response.text == "ok"
    assert "verified" in log.read_text()


def test_page_parsers():
    found = alcdef_web.parse_search_results(fakes.SEARCH_PAGE)
    assert found == [(7, "Fixture"), (17, "Other")]
    assert alcdef_web.parse_search_results(fakes.LCDB_ONLY_PAGE) == []
    assert alcdef_web.parse_search_results(fakes.NO_MATCH_PAGE) == []
    with pytest.raises(ValueError):
        alcdef_web.parse_search_results("<html></html>")
    listing = alcdef_web.parse_listing(fakes.object_page(), 7, "Fixture")
    assert listing.block_ids == ["1", "2"]
    assert listing.sessions[0].magband == "V"
    with pytest.raises(ValueError):
        alcdef_web.parse_listing(fakes.object_page(8), 7, "Fixture")
    reversed_listing = alcdef_web.ObjectListing(
        7, "Fixture", listing.block_ids, listing.sessions[::-1]
    )
    assert alcdef_web.listing_signature(listing) == alcdef_web.listing_signature(
        reversed_listing
    )


def test_fetch_and_download(tmp_path, config):
    log = tmp_path / "log.csv"
    session = fakes.Session(fakes.SEARCH_PAGE, fakes.object_page(), "STARTMETADATA\n")
    listing = alcdef_web.fetch_listing(session, 7, config, log)
    paths = alcdef_web.download_object(session, listing, tmp_path, config, log)
    assert paths[0].read_text() == "STARTMETADATA\n"
    # A second call reuses the file and makes no request.
    again = alcdef_web.download_object(session, listing, tmp_path, config, log)
    assert again == paths
    assert len(session.calls) == 3
    assert (
        alcdef_web.fetch_listing(fakes.Session(fakes.NO_MATCH_PAGE), 7, config, log)
        is None
    )


def test_download_lcdb(tmp_path, config, monkeypatch):
    monkeypatch.setattr(lcdb.requests, "Session", lambda: fakes.Session("zip"))
    path = lcdb.download_lcdb(tmp_path, config, tmp_path / "log.csv")
    assert path.read_bytes() == b"zip"
    assert lcdb.download_lcdb(tmp_path, config, tmp_path / "log.csv") == path
