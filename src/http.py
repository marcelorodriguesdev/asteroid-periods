"""Polite, logged HTTP requests."""

import logging
import time
from pathlib import Path
from typing import Any

import requests

from src.access_log import log_access

logger = logging.getLogger(__name__)


def request(
    session: requests.Session,
    url: str,
    excerpt: str,
    log_path: Path,
    download: dict[str, Any],
    data: list[tuple[str, str]] | None = None,
) -> requests.Response:
    """Send one request after a pause and record it in the access log.

    Parameters
    ----------
    session : requests.Session
        Session holding the site cookie.
    url : str
        Target address.
    excerpt : str
        Description of what is being retrieved.
    log_path : Path
        Access log CSV.
    download : dict
        ``download`` section of the configuration (delays in seconds).
    data : list of tuple, optional
        Form fields; a POST is sent when given.

    Returns
    -------
    requests.Response
        Successful response. HTTP errors raise.
    """
    time.sleep(download["request_delay_seconds"])
    headers = {"User-Agent": download["user_agent"]}
    method = "GET" if data is None else "POST"
    logger.info("%s %s (%s)", method, url, excerpt)
    try:
        response = session.request(
            method,
            url,
            data=data,
            headers=headers,
            timeout=download["timeout_seconds"],
        )
        response.raise_for_status()
    except requests.RequestException as error:
        log_access(log_path, url, excerpt, f"unverified: {error}")
        raise
    log_access(log_path, url, excerpt)
    return response
