"""Offline reverse geocoding: GPS coordinates -> nearest place name.

Data: GeoNames (https://www.geonames.org, CC BY 4.0) - every place with at least
500 inhabitants, region names, and country names from CLDR (via Babel) in
English, Finnish and Swedish. Downloaded once (~14 MB) into DATA/geo/, then
everything runs locally. Only the generic GeoNames files are fetched; no photo
locations ever leave this computer.

A photo gets the nearest place, plus the nearest town (>= 5,000 people) if that
is a different place within 25 km, so a photo from a small village is found by
the town's name too. The nearest city (>= 50,000) within 40 km is searchable as
well, so photos from Espoo's villages are found with "Espoo". Searchable names include Finnish/Swedish forms for Nordic
and Baltic places (Hanko/Hangö) and other-language names of big cities
(Tukholma, Lontoo).

The other direction, `find(names)`: a place name typed in a query -> its
coordinates (the most populous place of that name), for "near Inkoo".
"""

from __future__ import annotations

import io
import json
import os
import threading
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GEONAMES = "https://download.geonames.org/export/dump/"
PLACE_VERSION = 2  # bump to recompute place names for all photos
EARTH_KM = 6371.0
TOWN_POPULATION = 5000
TOWN_RADIUS_KM = 25.0
CITY_POPULATION = 50_000   # also searchable: the nearest city within CITY_RADIUS_KM (Espoo, Helsinki)
CITY_RADIUS_KM = 40.0
CITY_LABEL_KM = 15.0       # the label says "near <city>" when one is this close, else "near <town>"
NEAR_KM = 15.0  # farther than this from the nearest place: "23 km from X"
ALT_NAME_COUNTRIES = {"FI", "AX", "SE", "NO", "DK", "IS", "EE", "LV", "LT"}
ALT_NAME_POPULATION = 100_000
# Common English names CLDR doesn't use.
# Finnish regions in Finnish: also village names ("Lappi" in Satakunta), but in a query they mean the region.
REGION_NAMES = {"LAPPI", "UUSIMAA", "PIRKANMAA", "SATAKUNTA", "AHVENANMAA", "KAINUU", "POHJANMAA", "KARJALA",
                "SAVO", "HÄME", "KYMENLAAKSO", "KESKI", "ETELÄ", "POHJOIS", "VARSINAIS", "PÄIJÄT", "KANTA"}
COUNTRY_ALIASES = {"TR": ["Turkey"], "CZ": ["Czech Republic"], "US": ["USA"], "GB": ["UK", "England"],
                   "NL": ["Holland"], "RU": ["Venäjä"], "CV": ["Cape Verde"]}


@dataclass
class Located:
    """A place found by name."""
    name: str         # as GeoNames writes it: "Inkoo"
    label: str        # "Inkoo, Uusimaa, Finland"
    lat: float
    lon: float
    population: int


def distance_km(lat1, lon1, lat2, lon2):
    """Great-circle distance; numpy arrays welcome."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=np.float64)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


@dataclass
class Place:
    label: str        # "Tvärminne (near Hanko), Uusimaa, Finland"
    names: str        # searchable: place, town, region and country names in several languages
    country: str
    km: float


def _latin(s: str) -> bool:
    return all(ord(c) < 0x250 or c in "’‘" for c in s)


def _unit(lat, lon) -> np.ndarray:
    lat, lon = np.radians(np.asarray(lat, dtype=np.float64)), np.radians(np.asarray(lon, dtype=np.float64))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


class Geocoder:
    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir) / "geo"
        self._lock = threading.Lock()
        self._loaded = False

    # ---- data files -------------------------------------------------------------

    @property
    def index_file(self) -> Path:
        return self.dir / "places.json"

    def available(self) -> bool:
        return self.index_file.exists()

    def download(self, timeout: float = 120) -> None:
        """Fetch the GeoNames files and build the local index (one-time, ~14 MB)."""
        self.dir.mkdir(parents=True, exist_ok=True)

        def fetch(name: str) -> bytes:
            req = urllib.request.Request(GEONAMES + name, headers={"User-Agent": "photo-embed"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()

        with zipfile.ZipFile(io.BytesIO(fetch("cities500.zip"))) as z:
            cities = z.read("cities500.txt").decode("utf-8")
        admin1 = fetch("admin1CodesASCII.txt").decode("utf-8")
        self._build(cities, admin1)

    def _build(self, cities: str, admin1_text: str) -> None:
        from babel import Locale

        admin1 = {}
        for line in admin1_text.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                admin1[parts[0]] = parts[1]
        countries: dict[str, list[str]] = {}
        locales = [Locale.parse(x) for x in ("en", "fi", "sv")]
        for code in locales[0].territories:
            if len(code) == 2 and code.isalpha():
                names = [loc.territories.get(code) for loc in locales] + COUNTRY_ALIASES.get(code, [])
                countries[code] = list(dict.fromkeys(n for n in names if n))
        rows = []
        for line in cities.splitlines():
            f = line.split("\t")
            if len(f) < 15:
                continue
            name, ascii_name, alts, lat, lon, cc, a1, pop = f[1], f[2], f[3], f[4], f[5], f[8], f[10], f[14]
            pop = int(pop or 0)
            names = [name] + ([ascii_name] if ascii_name != name else [])
            if alts and (cc in ALT_NAME_COUNTRIES or pop >= ALT_NAME_POPULATION):
                names += [a for a in alts.split(",") if a and _latin(a) and len(a) <= 40 and not a.isupper()]
            rows.append([round(float(lat), 5), round(float(lon), 5), pop, cc, admin1.get(f"{cc}.{a1}", ""),
                         list(dict.fromkeys(names))])
        tmp = self.index_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"countries": countries, "places": rows}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.index_file)

    # ---- lookup ---------------------------------------------------------------------

    def _load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            data = json.loads(self.index_file.read_text(encoding="utf-8"))
            places = data["places"]
            self.countries = data["countries"]
            self.cc = [p[3] for p in places]
            self.region = [p[4] for p in places]
            self.names = [p[5] for p in places]
            self.xyz = _unit([p[0] for p in places], [p[1] for p in places]).astype(np.float32)
            self.lat = np.array([p[0] for p in places])
            self.lon = np.array([p[1] for p in places])
            self.pop = pop = np.array([p[2] for p in places])
            self._by_name: dict[str, list[tuple[int, str]]] | None = None
            self.towns = np.flatnonzero(pop >= TOWN_POPULATION)
            self.cities = np.flatnonzero(pop >= CITY_POPULATION)
            self._loaded = True

    def lookup(self, coords: list[tuple[float, float]], chunk: int = 64) -> list[Place]:
        if not coords:
            return []
        self._load()
        pts = _unit([c[0] for c in coords], [c[1] for c in coords]).astype(np.float32)
        town_xyz, city_xyz = self.xyz[self.towns], self.xyz[self.cities]
        out: list[Place] = []

        def nearest(p, subset_xyz, subset):
            dots = p @ subset_xyz.T
            best = np.argmax(dots, axis=1)
            km = EARTH_KM * np.arccos(np.clip(dots[np.arange(len(p)), best], -1, 1))
            return subset[best], km

        for i in range(0, len(pts), chunk):
            p = pts[i:i + chunk]
            near, near_km = nearest(p, self.xyz, np.arange(len(self.xyz)))
            town, town_km = nearest(p, town_xyz, self.towns)
            city, city_km = nearest(p, city_xyz, self.cities)
            for j in range(len(p)):
                n, t, c = int(near[j]), int(town[j]), int(city[j])
                t = t if t != n and town_km[j] <= TOWN_RADIUS_KM else None
                c = c if c != n and city_km[j] <= CITY_RADIUS_KM else None
                label_near = c if c is not None and city_km[j] <= CITY_LABEL_KM else t
                out.append(self._place(n, float(near_km[j]), label_near, [x for x in (t, c) if x is not None]))
        return out

    def _name_table(self) -> dict[str, list[tuple[int, str]]]:
        """Normalised name ("INKOO", "RIVA DEL GARDA") -> place indexes. Built on first use (~1 s)."""
        from .ocr import normalize

        self._load()
        with self._lock:
            if self._by_name is None:
                table: dict[str, list[tuple[int, str]]] = {}
                for i, names in enumerate(self.names):
                    for name in names:
                        table.setdefault(normalize(name), []).append((i, name))
                self._by_name = table
        return self._by_name

    def country_names(self) -> set[str]:
        from .ocr import normalize

        self._load()
        return {normalize(n) for names in self.countries.values() for n in names}

    def find(self, names: list[str] | set[str], min_population: int = 0) -> Located | None:
        """The most populous place called any of these names (normalised), or None.
        The name is given as matched ("Inkoo", though GeoNames calls it Ingå)."""
        table = self._name_table()
        found = [(i, name) for n in names if n not in REGION_NAMES
                 for i, name in table.get(n, []) if self.pop[i] >= min_population]
        if not found:
            return None
        i, name = max(found, key=lambda f: self.pop[f[0]])
        main, region, country = self.names[i][0], self.region[i], self.countries.get(self.cc[i], [self.cc[i]])[0]
        label = name + (f" ({main})" if main != name else "")
        label += "".join(f", {x}" for x in (region, country) if x and x not in (name, main))
        return Located(name, label, float(self.lat[i]), float(self.lon[i]), int(self.pop[i]))

    def _place(self, n: int, km: float, town: int | None, extra: list[int] = ()) -> Place:
        name, cc, region = self.names[n][0], self.cc[n], self.region[n]
        country_names = self.countries.get(cc, [cc])
        label = name if km <= NEAR_KM else f"{km:.0f} km from {name}"
        if town is not None and km <= NEAR_KM:  # "15 km from Box (near X)" would just confuse
            label += f" (near {self.names[town][0]})"
        label += "".join(f", {x}" for x in (region, country_names[0]) if x and x != name)
        names = list(self.names[n])
        for x in dict.fromkeys(([town] if town is not None else []) + list(extra)):
            names += self.names[x]
        names += [region] + country_names
        # names with digits ("Itä-Pakila 66") would match sail numbers and other codes: leave them out
        names = [x for x in names if x and not any(ch.isdigit() for ch in x)]
        return Place(label=label, names=" ".join(dict.fromkeys(names)), country=cc, km=round(km, 1))


_GEOCODERS: dict[str, Geocoder] = {}


def geocoder(data_dir: Path) -> Geocoder:
    key = os.path.abspath(data_dir)
    if key not in _GEOCODERS:
        _GEOCODERS[key] = Geocoder(Path(data_dir))
    return _GEOCODERS[key]
