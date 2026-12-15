"""Date expressions in search queries (English, Finnish, Swedish).

`parse(query, today)` finds date expressions, removes them from the query and
returns the date ranges they mean:

    "sailing photos from last October"  -> "sailing photos", [2026-10-01, 2026-11-01)
    "kesällä 2025 purjevene"            -> "purjevene",      [2025-06-01, 2025-09-01)
    "FIN 2716 2024"                     -> "FIN 2716",       [2024-01-01, 2025-01-01)

Rules worth knowing:
- Ranges are half-open [start, end) on the photo's local capture date.
- A month or season without a year means the most recent one that has begun;
  "last October" / "viime kesänä" means the most recent one that has *ended*.
- Seasons are meteorological: spring Mar–May, summer Jun–Aug, autumn Sep–Nov,
  winter Dec–Feb. "winter 2025" is Dec 2024 – Feb 2025 (its Jan/Feb are in 2025).
- "Any October": `every/each/any October`, `Octobers`, `joka lokakuu`,
  `lokakuisin`, `lokakuiset`, `lokakuinen` (and its other forms), `varje oktober`;
  seasons: `every summer`, `summers`, `joka kesä`, `kesäisin`, `varje sommar`.
  With a span of years: `October 2020-2026`, `kesäisin 2020–2024`. ("kesäinen",
  "talvinen" are left alone: they say how a photo looks.)
- Holidays (Christmas, New Year, Easter, Midsummer, May Day, Shrovetide,
  Independence Day) mean their days: "juhannus 2021" is Fri 25 – Sun 27 June
  2021, "last Christmas" the latest that has ended. Without a year, every year:
  Christmas photos are usually wanted from all Christmases. "Christmas tree",
  "Easter eggs" are things seen on other days too, left to the image search.
- "Before last": "the summer before last", "toissa kesänä", "year before last".
- A bare 4-digit year counts as a date only if it is plausible (1900..next
  year) and doesn't look like a sail number: "FRA 2015" stays text, as does
  anything in quotes ("2015").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

MONTHS_EN = ["january", "february", "march", "april", "may", "june", "july", "august",
             "september", "october", "november", "december"]
MONTHS_EN_ABBR = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MONTHS_SV = ["januari", "februari", "mars", "april", "maj", "juni", "juli", "augusti",
             "september", "oktober", "november", "december"]
MONTHS_FI = ["tammi", "helmi", "maalis", "huhti", "touko", "kesä", "heinä", "elo",
             "syys", "loka", "marras", "joulu"]  # + "kuu" + case ending (not "kuva"!)
_FI_KUU = r"kuu(?:n|ssa|sta|lla|lta|hun|ta|lle)?"
MONTH_LABEL = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

SEASON_START = {"spring": 3, "summer": 6, "autumn": 9, "winter": 12}
SEASON_WORDS = {
    "spring": ["spring", "kevät", "kevään", "keväällä", "keväältä", "vår", "våren"],
    "summer": ["summer", "kesä", "kesän", "kesällä", "kesältä", "kesänä", "sommar", "sommaren"],
    "autumn": ["autumn", "fall", "syksy", "syksyn", "syksyllä", "syksyltä", "syksynä", "höst", "hösten"],
    "winter": ["winter", "talvi", "talven", "talvella", "talvelta", "talvena", "vinter", "vintern"],
}
# Words that are dates only next to a year or a modifier ("may" the verb, "fall", Swedish "vår" = our).
NEEDS_CONTEXT = {"may", "march", "mars", "fall", "vår"}

LAST = r"last|past|previous|viime|förra|förra året"
THIS = r"this|tänä|tällä|denna|den här|i år"
PREP = r"(?:(?<![\w-])(?:from|in|during|on|of|taken in|taken|på|från|under|i)\s+)?"  # must start a word
PREPC = r"(?:(?<![\w-])(?P<prep>from|in|during|on|taken in|taken|på|från|under|i)\s+)?"  # captured: gives context  # captured: gives context


@dataclass
class DateFilter:
    ranges: list[tuple[date, date]] = field(default_factory=list)  # half-open [start, end)
    labels: list[str] = field(default_factory=list)
    # recurring: {"months": [10], "years": [2020, 2026] or None}: these months of any (or those) years
    every: list[dict] = field(default_factory=list)

    @property
    def label(self) -> str:
        return " or ".join(self.labels)

    def __bool__(self) -> bool:
        return bool(self.ranges or self.every)


@dataclass
class ParsedQuery:
    text: str                  # the query with date expressions removed
    dates: DateFilter


# ---- ranges & labels ---------------------------------------------------------

def _month_range(y: int, m: int) -> tuple[date, date]:
    end = date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)
    return date(y, m, 1), end


def _season_range(season: str, y: int) -> tuple[date, date]:
    """Season `y`: for winter, the one whose January is in `y`."""
    if season == "winter":
        return date(y - 1, 12, 1), date(y, 3, 1)
    start = SEASON_START[season]
    return date(y, start, 1), _month_range(y, start + 2)[1]


def _add_months(d: date, n: int) -> date:
    y, m = divmod(d.month - 1 + n, 12)
    year, month = d.year + y, m + 1
    return date(year, month, min(d.day, 28 if month == 2 else 30 if month in (4, 6, 9, 11) else 31))


def _fmt_span(a: date, b: date) -> str:
    """Month span of a half-open range, e.g. "Jun–Aug 2025" or "Dec 2025 – Feb 2026"."""
    last = b - timedelta(days=1)
    if a.year == last.year:
        return f"{MONTH_LABEL[a.month - 1]}–{MONTH_LABEL[last.month - 1]} {a.year}"
    return f"{MONTH_LABEL[a.month - 1]} {a.year} – {MONTH_LABEL[last.month - 1]} {last.year}"


def _fmt_range(a: date, b: date) -> str:
    last = b - timedelta(days=1)
    if a == last:
        return f"{a.day} {MONTH_LABEL[a.month - 1]} {a.year}"
    if a.year == last.year and a.month == last.month:
        return f"{a.day}–{last.day} {MONTH_LABEL[a.month - 1]} {a.year}"
    if a.year == last.year:
        return f"{a.day} {MONTH_LABEL[a.month - 1]} – {last.day} {MONTH_LABEL[last.month - 1]} {a.year}"
    return f"{a.isoformat()} – {last.isoformat()}"


# ---- the parser ----------------------------------------------------------------

def _month_index(word: str) -> int | None:
    w = word.lower()
    for table in (MONTHS_EN, MONTHS_SV):
        if w in table:
            return table.index(w) + 1
    if w in MONTHS_EN_ABBR or w == "sept":
        return 9 if w == "sept" else MONTHS_EN_ABBR.index(w) + 1
    m = re.fullmatch(r"(" + "|".join(MONTHS_FI) + r")" + _FI_KUU, w)
    if m:
        return MONTHS_FI.index(m.group(1)) + 1
    return None


# Recurring forms: "lokakuut", "lokakuisin", "lokakuinen", "lokakuisena"...; "kesäisin", "talvisin"
_FI_KUU_EVERY = r"ku(?:ut|iden|itten|ina|issa|ihin|isin|inen|is(?:en|ena|et|ia|ten|iin|essa|ella|elta|esta|eksi|issa|illa))"
_FI_SEASON_EVERY = {"keväisin": "spring", "kesäisin": "summer", "syksyisin": "autumn", "talvisin": "winter",
                    "keväät": "spring", "kesät": "summer", "syksyt": "autumn", "talvet": "winter"}
SEASON_MONTHS = {"spring": [3, 4, 5], "summer": [6, 7, 8], "autumn": [9, 10, 11], "winter": [12, 1, 2]}


def _recurring(word: str) -> list[int] | None:
    """Months meant by a month or season word, plural or adverbial forms included."""
    w = word.lower()
    m = re.fullmatch(r"(" + "|".join(MONTHS_FI) + r")(?:" + _FI_KUU + "|" + _FI_KUU_EVERY + ")", w)
    if m:
        return [MONTHS_FI.index(m.group(1)) + 1]
    if w in _FI_SEASON_EVERY:
        return SEASON_MONTHS[_FI_SEASON_EVERY[w]]
    for cand in (w, w[:-1] if w.endswith("s") else w):
        mo = _month_index(cand) if cand in MONTHS_EN or cand not in MONTHS_EN_ABBR else None  # not "oct"
        if mo:
            return [mo]
        season = _season_of(cand)
        if season:
            return SEASON_MONTHS[season]
    return None


def _season_of(word: str) -> str | None:
    w = word.lower()
    for season, words in SEASON_WORDS.items():
        if w in words:
            return season
    return None


# ---- holidays --------------------------------------------------------------------

def easter(y: int) -> date:
    """Easter Sunday (Gregorian; the anonymous algorithm)."""
    a, b, c = y % 19, y // 100, y % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(y, month, day + 1)


def _midsummer_eve(y: int) -> date:
    """Finnish and Swedish Midsummer Eve: the Friday from 19 to 25 June."""
    d = date(y, 6, 19)
    return d + timedelta(days=(4 - d.weekday()) % 7)


def _days(a: date, n: int) -> tuple[date, date]:
    return a, a + timedelta(days=n)


# name -> (label, days of year y as a half-open range, word forms (regex, English / Finnish / Swedish))
HOLIDAYS: dict[str, tuple[str, object, str]] = {
    "christmas_eve": ("Christmas Eve", lambda y: _days(date(y, 12, 24), 1),
                      r"christmas\s+eve|xmas\s+eve|joulu?aat(?:to|tona|on|toon|tona)|julafton(?:en)?"),
    "christmas": ("Christmas", lambda y: _days(date(y, 12, 24), 3),
                  r"christmas|xmas|joulu(?:n|na|ksi|lla|lta|sta|ssa|un|a)?|joulupyhinä|joulupyhät|jul(?:en)?"),
    "new_years_eve": ("New Year's Eve", lambda y: _days(date(y, 12, 31), 2),
                      r"new\s+year'?s\s+eve|uudenvuoden\s*aat(?:to|tona|on|toon)|nyårsafton(?:en)?"),
    "new_year": ("New Year", lambda y: _days(date(y - 1, 12, 31), 2),
                 r"new\s+year'?s?(?:\s+day)?|uusi\s*vuosi|uutena\s*vuotena|uudenvuoden(?:\s*päivä(?:nä)?)?|"
                 r"nyår(?:et)?|nyårsdag(?:en)?"),
    "midsummer": ("Midsummer", lambda y: _days(_midsummer_eve(y), 3),
                  r"midsummer(?:'s)?(?:\s+(?:eve|day))?|juhannus(?:aatto|aattona|päivä|päivänä)?|"
                  r"juhannuks(?:ena|en|eksi|elta|esta|essa|ella)|midsommar(?:en|afton)?"),
    "easter": ("Easter", lambda y: (easter(y) - timedelta(days=2), easter(y) + timedelta(days=2)),
               r"easter(?:\s+(?:sunday|monday|weekend))?|good\s+friday|pääsiäi(?:nen|senä|sen|seksi|sestä|sellä)|"
               r"pitkäperjantai(?:na)?|påsk(?:en|helgen|afton)?|långfredag(?:en)?"),
    "vappu": ("May Day", lambda y: _days(date(y, 4, 30), 2),
              r"may\s+day|walpurgis(?:\s+night)?|vap(?:pu|puna|un|puaatto|puaattona|uksi)|"
              r"valborg(?:smässoafton)?|första\s+maj"),
    "laskiainen": ("Shrovetide", lambda y: (easter(y) - timedelta(days=50), easter(y) - timedelta(days=46)),
                   r"shrovetide|shrove\s+(?:tuesday|sunday)|laskiai(?:nen|sena|sen|seksi|sesta|sella|stiistai)|"
                   r"fastlag(?:en)?|fettisdag(?:en)?"),
    "independence_day": ("Independence Day", lambda y: _days(date(y, 12, 6), 1),
                         r"independence\s+day|itsenäisyyspäiv(?:ä|änä|än)|självständighetsdag(?:en)?"),
}
# plural or adverbial forms: any year
_HOLIDAY_EVERY = {"christmases": "christmas", "joulut": "christmas", "jouluisin": "christmas",
                  "jouluina": "christmas", "juhannukset": "midsummer", "juhannuksina": "midsummer",
                  "juhannuksisin": "midsummer", "pääsiäiset": "easter", "pääsiäisinä": "easter", "vaput": "vappu",
                  "vappuina": "vappu", "vappuisin": "vappu", "laskiaiset": "laskiainen", "laskiaisina": "laskiainen"}
FIRST_YEAR = 1950   # "Christmas" without a year: every Christmas from this year on


def _holiday_of(word: str) -> str | None:
    w = re.sub(r"\s+", " ", word.lower())
    if w in _HOLIDAY_EVERY:
        return _HOLIDAY_EVERY[w]
    for key, (_, _, forms) in HOLIDAYS.items():
        if re.fullmatch(forms, w, flags=re.IGNORECASE):
            return key
    return None


_HOLIDAY_WORDS = "|".join([f"(?:{f})" for _, _, f in HOLIDAYS.values()]
                          + sorted(_HOLIDAY_EVERY, key=len, reverse=True))
BEFORE_LAST = r"toissa|förrförra"
# "Christmas tree", "Easter eggs": things, not days (Christmas trees stand for weeks); left to the image search
_HOLIDAY_THINGS = (r"(?:trees?|lights?|cards?|decorations?|ornaments?|markets?|party|parties|presents?|gifts?|"
                   r"carols?|sweaters?|jumpers?|stockings?|cookies?|eggs?|bunny|bunnies|lil(?:y|ies)|witch(?:es)?)")


_MONTH_WORDS = "|".join(sorted(set(MONTHS_EN + MONTHS_SV + MONTHS_EN_ABBR + ["sept"]), key=len, reverse=True))
_FI_MONTH = r"(?:" + "|".join(MONTHS_FI) + r")" + _FI_KUU
_SEASON_WORDS = "|".join(sorted({w for ws in SEASON_WORDS.values() for w in ws}, key=len, reverse=True))
_FI_MONTH_EVERY = r"(?:" + "|".join(MONTHS_FI) + r")" + _FI_KUU_EVERY
# "Octobers", "summers" ("mays", "marches" and "falls" mean other things)
_EN_PLURAL = (r"(?:(?:" + "|".join(sorted(set(MONTHS_EN) - {"may", "march"}, key=len, reverse=True))
              + r")s|springs|summers|autumns|winters)")
_FI_SEASON_EVERY_RE = "|".join(_FI_SEASON_EVERY)
_YEAR = r"(?:19|20)\d{2}"
_B = r"(?<![\w-])"   # left word boundary (unicode-aware, '-' counts as part of a word)
_E = r"(?![\w-])"


class _Parser:
    def __init__(self, query: str, today: date):
        self.text = query
        self.today = today
        self.out = DateFilter()

    def add(self, a: date, b: date, label: str | None = None) -> None:
        self.out.ranges.append((a, b))
        self.out.labels.append(label or _fmt_range(a, b))

    def sub(self, pattern: str, handler) -> None:
        def repl(m: re.Match) -> str:
            return " \0 " if handler(m) is not False else m.group(0)  # \0 marks where a date was
        self.text = re.sub(pattern, repl, self.text, flags=re.IGNORECASE)

    def valid_year(self, y: int) -> bool:
        return 1900 <= y <= self.today.year + 1

    # -- handlers --

    def every(self, m):
        months = _recurring(m["w"])
        if not months:
            return False
        years = None
        if m["a"]:
            a, b = int(m["a"]), int(m["b"])
            if not (self.valid_year(a) and self.valid_year(b)) or b < a:
                return False
            years = [a, b]
        self.out.every.append({"months": months, "years": years})
        what = (MONTH_LABEL[months[0] - 1] if len(months) == 1
                else f"{next(s for s, ms in SEASON_MONTHS.items() if ms == months)} "
                     f"({MONTH_LABEL[months[0] - 1]}–{MONTH_LABEL[months[-1] - 1]})")
        self.out.labels.append(f"{what} {years[0]}–{years[1]}" if years else f"{what}, any year")

    def iso_range(self, m):
        try:
            a, b = date.fromisoformat(m["a"]), date.fromisoformat(m["b"])
        except ValueError:
            return False
        if b < a:
            return False
        self.add(a, b + timedelta(days=1))

    def iso_date(self, m):
        try:
            d = date.fromisoformat(m["d"])
        except ValueError:
            return False
        self.add(d, d + timedelta(days=1))

    def fi_date(self, m):  # 1.6.2025
        try:
            d = date(int(m["y"]), int(m["m"]), int(m["d"]))
        except ValueError:
            return False
        self.add(d, d + timedelta(days=1))

    def iso_month(self, m):
        y, mo = int(m["y"]), int(m["m"])
        if not self.valid_year(y):
            return False
        a, b = _month_range(y, mo)
        self.add(a, b, f"{MONTH_LABEL[mo - 1]} {y}")

    def last_n(self, m):
        n = int(m["n"])
        unit = m["unit"].lower()
        if n <= 0 or n > 5000:
            return False
        end = self.today + timedelta(days=1)
        if unit.startswith(("day", "päiv", "dag")):
            start = self.today - timedelta(days=n - 1)
        elif unit.startswith(("week", "viik", "veck")):
            start = self.today - timedelta(weeks=n) + timedelta(days=1)
        elif unit.startswith(("month", "kuukau", "månad")):
            start = _add_months(self.today, -n) + timedelta(days=1)
        else:  # years
            start = _add_months(self.today, -12 * n) + timedelta(days=1)
        self.add(start, end, f"last {n} {unit.lower()} ({_fmt_range(start, end)})")

    def relative(self, m):
        w = re.sub(r"\s+", " ", m.group("rel").lower())
        t = self.today
        if w in ("today", "tänään", "idag"):
            self.add(t, t + timedelta(days=1), f"today ({_fmt_range(t, t + timedelta(days=1))})")
        elif w in ("yesterday", "eilen", "igår"):
            y = t - timedelta(days=1)
            self.add(y, t, f"yesterday ({_fmt_range(y, t)})")
        elif w in ("this week", "tällä viikolla", "denna vecka", "den här veckan"):
            a = t - timedelta(days=t.weekday())
            self.add(a, a + timedelta(days=7))
        elif w in ("last week", "viime viikolla", "förra veckan"):
            a = t - timedelta(days=t.weekday() + 7)
            self.add(a, a + timedelta(days=7))
        elif w in ("this month", "tässä kuussa", "tämän kuun", "denna månad", "den här månaden"):
            self.add(*_month_range(t.year, t.month), f"{MONTH_LABEL[t.month - 1]} {t.year}")
        elif w in ("last month", "viime kuussa", "förra månaden"):
            y, mo = (t.year, t.month - 1) if t.month > 1 else (t.year - 1, 12)
            self.add(*_month_range(y, mo), f"{MONTH_LABEL[mo - 1]} {y}")
        elif w in ("this year", "tänä vuonna", "i år"):
            self.add(date(t.year, 1, 1), date(t.year + 1, 1, 1), str(t.year))
        elif w in ("last year", "viime vuonna", "i fjol", "förra året"):
            self.add(date(t.year - 1, 1, 1), date(t.year, 1, 1), str(t.year - 1))
        else:
            return False

    def holiday(self, m):
        """"Christmas 2019", "last Christmas", "juhannus", "every Easter", "pääsiäisinä 2020-2024".
        Without a year or modifier: every year (Christmas photos are usually wanted from all Christmases)."""
        word = m["h"]
        key = _holiday_of(word)
        if key is None:
            return False
        name, days, _ = HOLIDAYS[key]
        mod = re.sub(r"\s+", " ", (m["mod"] or "").lower().strip())
        if m["bl"]:
            mod = "before last"
        if word.lower() == "jul" and (m["y"] or m["a"]):   # "jul 2024": July (abbreviated), not Christmas
            return False
        t = self.today
        if m["y"]:
            y = int(m["y"])
            if not self.valid_year(y):
                return False
            a, b = days(y)
            self.add(a, b, f"{name} {y} ({_fmt_range(a, b)})")
            return
        if m["a"]:
            ya, yb = int(m["a"]), int(m["b"])
            if not (self.valid_year(ya) and self.valid_year(yb)) or yb < ya:
                return False
            years, label = range(ya, yb + 1), f"{name} {ya}–{yb}"
        elif mod:
            y = t.year + 1
            if re.fullmatch(THIS, mod):
                while days(y)[0] > t:                      # the most recent that has begun
                    y -= 1
            else:                                          # last, before last
                while days(y)[1] > t:                      # the most recent that has ended
                    y -= 1
                if mod in ("before last", "toissa", "förrförra"):
                    y -= 1
            a, b = days(y)
            self.add(a, b, f"{name} {y} ({_fmt_range(a, b)})")
            return
        else:
            years, label = range(FIRST_YEAR, t.year + 1), f"{name}, any year"
        for y in years:
            self.out.ranges.append(days(y))
        self.out.labels.append(label)

    def before_last(self, m):
        """"the summer before last", "toissa kesänä", "year before last", "toissa vuonna", "i förrfjol"."""
        w = (m["w"] or "").lower()
        if not w or re.fullmatch(r"years?|vuonna|vuosi|vuoden|året|år|fjol", w):
            y = self.today.year - 2
            self.add(date(y, 1, 1), date(y + 1, 1, 1), str(y))
            return
        season = _season_of(w) or _season_of(w.rstrip("n")) or {"kesänä": "summer"}.get(w)
        if season is None:
            return False
        t = self.today
        y = t.year + 1
        while _season_range(season, y)[1] > t:
            y -= 1
        a, b = _season_range(season, y - 1)
        self.add(a, b, f"{season} ({_fmt_span(a, b)})")

    def sv_last_season(self, m):  # i somras / i vintras / i våras / i höstas
        season = {"somras": "summer", "vintras": "winter", "våras": "spring", "höstas": "autumn"}[m["s"].lower()]
        self._season(season, None, "last")

    def month(self, m):
        word = m["mon"]
        mo = _month_index(word)
        if mo is None:
            return False
        mod = (m["mod"] or "").lower().strip()
        year = int(m["y"]) if m["y"] else None
        is_abbr = word.lower() in MONTHS_EN_ABBR + ["sept"] and word.lower() not in MONTHS_EN
        if word.lower() in NEEDS_CONTEXT and not (year or mod or m["prep"]):
            return False
        if is_abbr and not year:
            return False
        if year is not None and not self.valid_year(year):
            return False
        if year is None:
            t = self.today
            if mod and re.fullmatch(LAST, mod):
                year = t.year if mo < t.month else t.year - 1   # most recent fully past
            else:
                year = t.year if mo <= t.month else t.year - 1  # most recent that has begun
        a, b = _month_range(year, mo)
        self.add(a, b, f"{MONTH_LABEL[mo - 1]} {year}")

    def season(self, m):
        season = _season_of(m["sea"])
        if season is None:
            return False
        mod = (m["mod"] or "").lower().strip()
        year = int(m["y"]) if m["y"] else None
        if m["sea"].lower() in NEEDS_CONTEXT and not (year or mod or m["prep"]):
            return False
        if year is not None and not self.valid_year(year):
            return False
        kind = "last" if mod and re.fullmatch(LAST, mod) else "this" if mod else None
        self._season(season, year, kind)

    def _season(self, season: str, year: int | None, kind: str | None) -> None:
        t = self.today
        if year is None:
            # season "year" as in _season_range (winter: the year of its January)
            def started(y):
                return _season_range(season, y)[0] <= t
            def ended(y):
                return _season_range(season, y)[1] <= t
            y = t.year + 1
            test = ended if kind == "last" else started
            while not test(y):
                y -= 1
            year = y
        a, b = _season_range(season, year)
        self.add(a, b, f"{season} ({_fmt_span(a, b)})")

    def year_range(self, m):
        a, b = int(m["a"]), int(m["b"])
        if not (self.valid_year(a) and self.valid_year(b)) or b < a:
            return False
        self.add(date(a, 1, 1), date(b + 1, 1, 1), f"{a}–{b}")

    def year_kw(self, m):
        y = int(m["y"])
        if not self.valid_year(y):
            return False
        self.add(date(y, 1, 1), date(y + 1, 1, 1), str(y))

    def bare_year(self, m):
        y = int(m["y"])
        if not self.valid_year(y):
            return False
        before = self.text[:m.start()].rstrip()
        prev = before.split()[-1] if before.split() else ""
        if re.fullmatch(r"[A-ZÅÄÖ]{2,3}", prev):  # "FRA 2015", "FIN 2042": a sail number
            return False
        if before.count('"') % 2 == 1:           # inside quotes: literal text
            return False
        self.add(date(y, 1, 1), date(y + 1, 1, 1), str(y))

    def run(self) -> ParsedQuery:
        # "June or August 2025", "kesä- tai heinäkuussa 2025": the year belongs to both
        period = rf"(?:{_FI_MONTH}|{_MONTH_WORDS}|{_SEASON_WORDS})"
        self.text = re.sub(_B + rf"(?P<a>{period}){_E}(?P<mid>\s*(?:,|or|and|tai|ja|eller|och)\s+"
                           rf"(?:the\s+)?{period}{_E}\s+(?:of\s+)?)(?P<y>{_YEAR}){_E}",
                           lambda m: f"{m['a']} {m['y']}{m['mid']}{m['y']}", self.text, flags=re.IGNORECASE)
        iso = r"\d{4}-\d{2}-\d{2}"
        self.sub(PREP + _B + rf"(?P<a>{iso})\s*(?:\.\.|–|—|-|to|till)\s*(?P<b>{iso})" + _E, self.iso_range)
        self.sub(PREP + _B + rf"(?P<d>{iso})" + _E, self.iso_date)
        self.sub(PREP + _B + r"(?P<d>\d{1,2})\.(?P<m>\d{1,2})\.(?P<y>(?:19|20)\d{2})" + _E, self.fi_date)
        self.sub(PREP + _B + r"(?P<y>\d{4})-(?P<m>0[1-9]|1[0-2])" + _E, self.iso_month)
        self.sub(_B + r"(?:(?:in|during)\s+)?(?:the\s+)?(?:last|past|viimeiset|viimeisten|senaste)\s+(?P<n>\d{1,4})\s+"
                 r"(?P<unit>days?|weeks?|months?|years?|päivää|päivän|viikkoa|viikon|kuukautta|kuukauden|vuotta|vuoden|"
                 r"dagarna|dagar|veckorna|veckor|månaderna|månader|åren|år)" + _E, self.last_n)
        self.sub(_B + r"i\s+(?P<s>somras|vintras|våras|höstas)" + _E, self.sv_last_season)
        self.sub(PREP + _B + r"(?P<rel>today|tänään|idag|yesterday|eilen|igår|"
                 r"(?:this|last)\s+(?:week|month|year)|tällä\s+viikolla|viime\s+viikolla|tässä\s+kuussa|tämän\s+kuun|"
                 r"viime\s+kuussa|tänä\s+vuonna|viime\s+vuonna|denna\s+vecka|den\s+här\s+veckan|förra\s+veckan|"
                 r"denna\s+månad|den\s+här\s+månaden|förra\s+månaden|i\s+år|i\s+fjol|förra\s+året)" + _E, self.relative)
        # holidays: "Christmas 2019", "last Christmas", "the Christmas before last", "juhannuksena", "every Easter"
        yr = rf"(?:\s+(?P<a>{_YEAR})\s*(?:–|—|-|\.\.|to|till)\s*(?P<b>{_YEAR})|\s+(?:of\s+)?(?P<y>{_YEAR}))"
        self.sub(_B + r"(?:(?:at|around|over|for|during|on|in|from|i|på|under|kring|omkring|noin)\s+)?(?:the\s+)?"
                 rf"(?:(?P<mod>{BEFORE_LAST}|{LAST}|{THIS})\s*)?"
                 rf"(?:(?:every|each|any|all|joka|jokainen|varje|alla)\s+)?(?:the\s+)?(?P<h>{_HOLIDAY_WORDS}){_E}"
                 rf"(?!\s+{_HOLIDAY_THINGS}{_E})(?P<bl>\s+before\s+last)?{yr}?{_E}"
                 rf"(?:\s*,?\s*(?:(?:any|every|each)\s+year|joka\s+vuosi|vuosittain|varje\s+år){_E})?", self.holiday)
        if any(lb.endswith("any year") for lb in self.out.labels):   # "christmas dinner, any year"
            self.sub(_B + r",?\s*(?:(?:any|every|each)\s+year|joka\s+vuosi|vuosittain|varje\s+år)" + _E,
                     lambda m: None)
        # "the summer before last", "toissa kesänä", "the year before last", "toissa vuonna", "i förrfjol"
        self.sub(PREP + _B + rf"(?:the\s+)?(?P<w>{_SEASON_WORDS}|year)\s+before\s+last{_E}", self.before_last)
        self.sub(PREP + _B + rf"(?:{BEFORE_LAST})\s*(?P<w>{_SEASON_WORDS}|vuonna|vuoden|vuosi|året|år){_E}",
                 self.before_last)
        self.sub(_B + rf"i\s+förr(?P<w>fjol){_E}", self.before_last)
        # recurring: "every October", "lokakuisin", "Octobers 2020-2026", "October 2020-2026"
        period = rf"{_FI_MONTH}|{_MONTH_WORDS}|{_SEASON_WORDS}"
        every_word = rf"{_FI_MONTH_EVERY}|{_FI_SEASON_EVERY_RE}|{_EN_PLURAL}"
        span = rf"(?:\s+(?P<a>{_YEAR})\s*(?:–|—|-|\.\.|to|till)\s*(?P<b>{_YEAR}))"
        self.sub(PREP + _B + rf"(?:(?:every|each|any|all|joka|jokainen|varje|alla)\s+(?:the\s+)?)?"
                 rf"(?P<w>{every_word}|{period}){_E}{span}{_E}", self.every)
        self.sub(PREP + _B + rf"(?:(?:every|each|any|all)\s+(?:the\s+)?|(?:joka|jokainen|varje|alla)\s+)"
                 rf"(?P<w>{every_word}|{period}){_E}(?:{span})?{_E}", self.every)
        self.sub(PREP + _B + rf"(?:kaikki\s+)?(?P<w>{every_word}){_E}(?:{span})?{_E}", self.every)
        mod = rf"(?:(?P<mod>{LAST}|{THIS})\s+)?"
        self.sub(PREPC + _B + mod + rf"(?P<mon>{_FI_MONTH}|{_MONTH_WORDS})" + _E + rf"(?:\s+(?:of\s+)?(?P<y>{_YEAR}))?" + _E,
                 self.month)
        self.sub(PREPC + _B + mod + rf"(?:the\s+)?(?P<sea>{_SEASON_WORDS})" + _E + rf"(?:\s+(?:of\s+)?(?P<y>{_YEAR}))?" + _E,
                 self.season)
        self.sub(PREP + _B + rf"(?P<a>{_YEAR})\s*(?:–|—|-|\.\.|to|till)\s*(?P<b>{_YEAR})" + _E, self.year_range)
        self.sub(_B + rf"(?:in|year|vuonna|vuoden|vuodelta|år|året)\s+(?P<y>{_YEAR})" + _E, self.year_kw)
        self.sub(PREP + _B + rf"(?P<y>{_YEAR})" + _E, self.bare_year)
        # joining words next to a removed date: "boats june and july 2024", "2024 or 2025"
        joiner = r"(?:,|or|and|tai|ja|eller|och)"
        text = re.sub(rf"\0\s*{joiner}(?=\s*\0)|(?<![\w-]){joiner}\s*(?=\0)|(?<=\0)\s*{joiner}(?![\w-])", " ",
                      self.text, flags=re.IGNORECASE)
        text = re.sub(r"\s+", " ", text.replace("\0", " ")).strip(" ,")
        # dangling prepositions left at the end ("photos from")
        text = re.sub(r"\s+(?:from|in|during|on|of|at|around|taken|från|under)$", "", text, flags=re.IGNORECASE)
        return ParsedQuery(text=text, dates=self.out)


def parse(query: str, today: date | None = None) -> ParsedQuery:
    return _Parser(query, today or date.today()).run()


# ---- dates from file names (fallback when EXIF has none) --------------------------

# 20250602, 2025-06-02, 2025_06_02, 2025.06.02, "2025 06 02" (same separator both times)
_FILENAME_DATE = re.compile(r"(?<!\d)((?:19|20)\d{2})([-_. ]?)(0[1-9]|1[0-2])\2(0[1-9]|[12]\d|3[01])(?!\d)")


def date_from_path(rel_path: str) -> str | None:
    """A capture date from a file or folder name like IMG_20250602_1234.jpg or "2025-06-02 Hanko"."""
    parts = rel_path.replace("\\", "/").split("/")[-2:]
    for part in reversed(parts):
        m = _FILENAME_DATE.search(part)
        if m:
            try:
                d = date(int(m.group(1)), int(m.group(3)), int(m.group(4)))
            except ValueError:
                continue
            if date(1990, 1, 1) <= d <= date.today() + timedelta(days=1):
                return d.isoformat()
    return None
