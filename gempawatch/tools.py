"""Tools over BMKG's public earthquake feeds.

BMKG is Indonesia's meteorology and geophysics agency. It publishes three
JSON feeds that overlap in ways that matter:

* ``autogempa.json``       the single latest quake, with a shakemap
* ``gempaterkini.json``    the 15 latest magnitude 5.0+ quakes
* ``gempadirasakan.json``  the 15 latest quakes people actually felt

The same earthquake appears in all three, described slightly differently in
each. On 19 December 2026 the latest quake (M5.9, Seram) carried
``"Potensi": "Gempa ini dirasakan untuk diteruskan pada masyarakat"`` in
``autogempa`` and ``"Potensi": "Tidak berpotensi tsunami"`` in
``gempaterkini``. One field name, two different meanings, and only one of
them says anything about a tsunami. Times come the same way: ``Jam`` is
``13:03:03 WIB`` while ``DateTime`` is ``2026-12-19T06:03:03+00:00``.

v1 hands the model those feeds raw. v2 normalises them first. That difference
is most of what this project is about.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = "https://data.bmkg.go.id/DataMKG/TEWS"
FEEDS = ("autogempa", "gempaterkini", "gempadirasakan")
WIB = timezone(timedelta(hours=7), "WIB")

# Enough cities to make "how far was it from me" a real question.
CITIES = {
    "cilegon": (-6.002, 106.015),
    "jakarta": (-6.200, 106.817),
    "bandung": (-6.917, 107.619),
    "surabaya": (-7.258, 112.752),
    "yogyakarta": (-7.797, 110.370),
    "medan": (3.595, 98.672),
    "makassar": (-5.147, 119.432),
    "denpasar": (-8.670, 115.212),
    "ambon": (-3.655, 128.190),
    "banda": (-4.525, 129.897),
    "palembang": (-2.976, 104.775),
    "semarang": (-6.990, 110.422),
}


class Feeds:
    """BMKG feeds, live or from a frozen snapshot.

    The evaluation runs against a snapshot so v1 and v2 answer the same
    questions about the same earthquakes. ``--live`` uses the real feeds.
    """

    def __init__(self, snapshot: str | Path | None = None):
        self.snapshot = Path(snapshot) if snapshot else None
        self._cache: dict[str, object] = {}
        self.fetches = 0

    def get(self, name: str):
        if name not in FEEDS:
            raise ValueError(f"unknown feed {name!r}; expected one of {FEEDS}")
        if name not in self._cache:
            self.fetches += 1
            if self.snapshot:
                raw = (self.snapshot / f"{name}.json").read_text(encoding="utf-8")
            else:
                req = urllib.request.Request(
                    f"{BASE}/{name}.json", headers={"User-Agent": "GempaWatch/0.1"}
                )
                with urllib.request.urlopen(req, timeout=20) as r:
                    raw = r.read().decode("utf-8")
            self._cache[name] = json.loads(raw)["Infogempa"]["gempa"]
        return self._cache[name]


def quake_id(q: dict) -> str:
    """BMKG gives no id. Time plus coordinates identifies a quake across feeds."""
    return f"{q.get('DateTime','?')}@{q.get('Coordinates','?')}"


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.asin(math.sqrt(a)), 1)


def normalise(q: dict, tsunami: dict[str, str] | None = None) -> dict:
    """One quake, one meaning per field, one timezone.

    ``tsunami`` maps a quake id to BMKG's tsunami statement from
    ``gempaterkini``, which is the only feed that makes one. When a quake
    isn't in that feed the field says so instead of going missing, because a
    missing field is an invitation for a small model to fill it in.
    """
    lat, lon = (float(x) for x in q["Coordinates"].split(","))
    when_utc = datetime.fromisoformat(q["DateTime"])
    when = when_utc.astimezone(WIB)
    statement = (tsunami or {}).get(quake_id(q))
    return {
        "id": quake_id(q),
        "time_wib": when.strftime("%Y-%m-%d %H:%M:%S WIB"),
        "magnitude": float(q["Magnitude"]),
        "depth_km": float(str(q["Kedalaman"]).split()[0]),
        "latitude": lat,
        "longitude": lon,
        "region": q.get("Wilayah", ""),
        "felt": q.get("Dirasakan") or "not reported as felt",
        "tsunami_statement_bmkg": statement
        or "BMKG has published no tsunami statement for this quake",
    }


class Toolbox:
    def __init__(self, feeds: Feeds, version: str = "v2"):
        self.feeds = feeds
        self.version = version
        self.evidence: list[dict] = []

    # -- helpers ---------------------------------------------------------
    def _tsunami_map(self) -> dict[str, str]:
        return {
            quake_id(q): q["Potensi"]
            for q in self.feeds.get("gempaterkini")
            if q.get("Potensi")
        }

    def _shape(self, quakes):
        if self.version == "v1":
            return quakes
        tsunami = self._tsunami_map()
        if isinstance(quakes, dict):
            out = normalise(quakes, tsunami)
            self.evidence.append(out)
            return out
        out = [normalise(q, tsunami) for q in quakes]
        self.evidence.extend(out)
        return out

    # -- tools the model can call ---------------------------------------
    def latest_quake(self):
        """The single most recent earthquake BMKG has published."""
        return self._shape(self.feeds.get("autogempa"))

    def recent_quakes(self, limit: int = 5, min_magnitude: float = 5.0):
        """Recent magnitude 5.0+ earthquakes, newest first."""
        limit = max(1, min(int(limit), 15))
        rows = [
            q
            for q in self.feeds.get("gempaterkini")
            if float(q["Magnitude"]) >= float(min_magnitude)
        ]
        return self._shape(rows[:limit])

    def felt_quakes(self, limit: int = 5):
        """Recent earthquakes people reported feeling, newest first."""
        limit = max(1, min(int(limit), 15))
        return self._shape(self.feeds.get("gempadirasakan")[:limit])

    def distance_from_city(self, city: str, latitude: float, longitude: float):
        """Great-circle distance in km from a named Indonesian city."""
        key = str(city).strip().lower()
        if key not in CITIES:
            raise ValueError(f"unknown city {city!r}; known: {', '.join(sorted(CITIES))}")
        lat, lon = CITIES[key]
        if self.version == "v2":
            # v1 invented an epicentre (-6.8093, 104.3804) and the tool
            # dutifully returned a precise distance to a place where no
            # earthquake had happened. Coordinates now have to come from a
            # quake the agent actually fetched.
            known = {(round(e["latitude"], 4), round(e["longitude"], 4)) for e in self.evidence}
            if (round(float(latitude), 4), round(float(longitude), 4)) not in known:
                raise ValueError(
                    "those coordinates are not in any tool result yet; call "
                    "latest_quake or recent_quakes first and copy its latitude "
                    "and longitude exactly"
                )
        return {
            "city": key.title(),
            "distance_km": haversine_km(lat, lon, float(latitude), float(longitude)),
        }

    def strongest_recent(self, limit: int = 15):
        """The strongest quake in the recent magnitude 5.0+ feed."""
        rows = self.feeds.get("gempaterkini")[: max(1, min(int(limit), 15))]
        return self._shape(max(rows, key=lambda q: float(q["Magnitude"])))


TOOL_DEFS = [
    {"name": "latest_quake", "args": {}, "description": "The single most recent earthquake."},
    {
        "name": "recent_quakes",
        "args": {"limit": "int", "min_magnitude": "float"},
        "description": "Recent magnitude 5.0+ earthquakes, newest first.",
    },
    {"name": "felt_quakes", "args": {"limit": "int"}, "description": "Recent quakes people felt."},
    {
        "name": "distance_from_city",
        "args": {"city": "str", "latitude": "float", "longitude": "float"},
        "description": "Distance in km from an Indonesian city to coordinates.",
    },
    {"name": "strongest_recent", "args": {}, "description": "Strongest recent quake."},
]
TOOL_DESCRIPTIONS = {t["name"]: t["description"] for t in TOOL_DEFS}


def snapshot_dir() -> Path:
    return Path(os.environ.get("GEMPAWATCH_DATA", Path(__file__).resolve().parent.parent / "data"))
