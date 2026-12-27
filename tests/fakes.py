"""Stand-ins for network responses; page layout mimics the ALCDEF forms."""

from datetime import date

from src.alcdef_web import ObjectListing, SessionEntry

_ROW = (
    "<tr><td><input type=radio name='selectedObject' value=\"{1}\" /></td>"
    "<td><font size=2>{0}</font></td></tr>"
)
SEARCH_PAGE = f"<form>{_ROW.format(7, 'Fixture')}{_ROW.format(17, 'Other')}</form>"
LCDB_ONLY_PAGE = f"<form name='doLCDBOnly'>{_ROW.format(7, 'Fixture')}</form>"
NO_MATCH_PAGE = "<font color='#ff0000'>No matches found</font>"


def object_page(number: int = 7) -> str:
    entry = (
        's:11:"SessionDate";s:10:"2020-01-0{}";'
        's:6:"Filter";s:1:"C";s:7:"MagBand";s:1:"V";'
    )
    boxes = "".join(
        f"<input type=checkbox checked name=lightcurves[] value='{i}' />"
        for i in (1, 2)
    )
    return (
        f"<input type='hidden' name='ObjNum' value='{number}'>"
        + entry.format(1)
        + entry.format(2)
        + boxes
    )


def listing(days: int = 6) -> ObjectListing:
    sessions = [SessionEntry(date(2020, 1, d + 1), "C", "V") for d in range(days)]
    ids = [str(i + 1) for i in range(days)]
    return ObjectListing(7, "Fixture", ids, sessions)


class Response:
    def __init__(self, text: str):
        self.text = text
        self.content = text.encode()

    def raise_for_status(self):
        pass


class Session:
    def __init__(self, *texts: str):
        self.texts = list(texts)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs.get("data")))
        return Response(self.texts.pop(0))
