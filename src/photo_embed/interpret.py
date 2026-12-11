"""Rule-based query interpretation: what the user typed -> a Query (see query.py).

Rules, in order (kept simple and predictable):

1. **Negations** ("no sunglasses", "NOT in Espoo", "-FIN2716"; see negation.py):
   a code or "quoted text" becomes not-text, the name of a person (People page)
   not-person, a word found in folder, place or tag names not-name, anything
   else not-looks-like (judged from the picture).
2. **Camera**: `camera:R5`, `kamera:`, `camera:"EOS 7D"`; several mean any of them.
3. **Dates** ("last October", "kesällä 2025", "2024"; see dates.py).
   **People** named on the People page ("Venla", "Venlan ja Kaisun kanssa",
   "Venla or Kaisu"; see persons.py) become person conditions; before places, so
   a name is never taken for a village.
   **Places** ("Inkoossa", "near Lohja"; see places.py) become a near condition:
   photos taken close by, the radius growing until some are found.
4. **Codes**: tokens containing a digit ("2748", "FIN2748" -> FIN + 2748) and
   "quoted text" must all appear in the photo's text.
5. **OR** (`or`, `tai`, `eller`) joins the word, "quoted phrase" or (group) on each
   side, and binds tighter than the words around it: `FIN-2716 FIN-583 OR FIN-947`
   is 2716 and (583 or 947); `FIN 583 OR FIN 947` keeps the letters with their numbers.
   Codes on both sides: photos with either text. Words on both sides: visual
   alternatives ("sunset boats OR ships" = "sunset boats" or "sunset ships").
   A code OR a word is not supported: the OR is ignored (and reported).
6. **Words**: the rest is what to look for visually (translated to English), and
   its words also boost photos with them in folder, place or tag names.
   With `lang="auto"` the language is detected (lang.py). A one-word query is
   translated twice, as typed and capitalised: the translation model often
   answers differently ("kännykkä" -> "mobile", "Kännykkä" -> "Cell phone"), and
   both are searched as alternatives.

Words checked against folder, place and tag names (boost words, negated words)
also match other forms of the same word found there ("Espoossa" ~ Espoo; see
morph.py), unless the language is set to English or Swedish. The forms found
are recorded in `Query.forms`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date

from . import morph
from .dates import parse as parse_dates
from .lang import detect as detect_language
from .places import find_place, may_be_place
from .negation import OR_WORDS, split_negations
from .ocr import normalize
from .query import All, Any, Camera, Cond, Date, Ignored, LooksLike, Name, Near, Not, Person, Query, Text, Visual

QUOTED = re.compile(r'"([^"]+)"')
CAMERA = re.compile(r'(?<!\S)(?:camera|kamera|cam):(?:"([^"]+)"|(\S+))', re.IGNORECASE)

# Generic words that would otherwise match folder names like "Photos 2020".
STOPWORDS = {
    "PHOTO", "PHOTOS", "PICTURE", "PICTURES", "PIC", "PICS", "IMAGE", "IMAGES", "SHOT", "SHOTS",
    "THE", "AND", "WITH", "FROM", "FOR", "OF", "IN", "ON", "AT", "TO", "SOME", "ALL", "ANY",
    "KUVA", "KUVAT", "KUVIA", "KUVAA", "VALOKUVA", "VALOKUVAT", "JA", "TAI",
    "BILD", "BILDER", "FOTO", "FOTON", "OCH", "MED",
}


MAX_ALTERNATIVES = 8
_JOIN = "with|and|but|ja|mutta|med|och|men"
_OR_TOKEN = re.compile(r'"[^"]*"|[()]|[^\s()"]+')
_PREFIX = re.compile(r"[^\W\d_]{2,3}")  # "FIN" in "FIN 583"


def _is_code(text: str) -> bool:
    return text.startswith('"') or any(c.isdigit() for c in text)


def split_or(text: str, text_only: bool = False) -> tuple[list[str | list[str]], list[tuple[list[str], str]],
                                                          list[Ignored]]:
    """Find OR groups. Returns (segments: text, or a list of word alternatives;
    code groups: (alternatives, source); ignored ORs)."""
    toks = [(m.start(), m.end(), m.group()) for m in _OR_TOKEN.finditer(text)]
    units: list[tuple[int, int, str]] = []  # (start, end, text): a token, or a (group) without its parens
    inner_or: dict[int, tuple] = {}         # unit index -> split_or() of a "(a or b)" group
    i = 0
    while i < len(toks):
        start, end, tok = toks[i]
        if tok == "(":
            depth, j = 1, i + 1
            while j < len(toks) and depth:
                depth += {"(": 1, ")": -1}.get(toks[j][2], 0)
                j += 1
            if depth:  # no closing paren: ignore the "("
                i += 1
                continue
            inner = " ".join(t for _, _, t in toks[i + 1:j - 1] if t not in "()")
            if any(t.lower() in OR_WORDS for _, _, t in toks[i + 1:j - 1]):
                inner_or[len(units)] = split_or(inner, text_only)
            if inner:
                units.append((start, toks[j - 1][1], inner))
            i = j
            continue
        if tok != ")":
            units.append((start, end, tok))
        i += 1

    def is_or(n: int) -> bool:
        return units[n][2].lower() in OR_WORDS and n not in inner_or

    def is_prefix(n: int) -> bool:
        return bool(_PREFIX.fullmatch(units[n][2])) and units[n][2].upper() not in STOPWORDS and not is_or(n)

    segments: list[str | list[str]] = []
    codes: list[tuple[list[str], str]] = []
    ignored: list[Ignored] = []
    n = 0
    while n < len(units):
        if is_or(n):  # an OR without a left side: drop it
            n += 1
            continue
        if n in inner_or:  # "(boats or ships) sunset"
            sub_segments, sub_codes, sub_ignored = inner_or[n]
            segments += sub_segments
            codes += sub_codes
            ignored += sub_ignored
            n += 1
            continue
        # the left operand: "FIN 583 OR ..." keeps its letters
        if (n + 1 < len(units) and is_prefix(n) and _is_code(units[n + 1][2]) and not units[n + 1][2].startswith('"')
                and n + 2 < len(units) and is_or(n + 2)):
            ops, last = [(n, n + 1)], n + 1
        else:
            ops, last = [(n, n)], n
        while last + 2 < len(units) and is_or(last + 1) and not is_or(last + 2):
            a = last + 2
            b = a + 1 if (a + 1 < len(units) and is_prefix(a) and _is_code(units[a + 1][2])) else a
            ops.append((a, b))
            last = b
        if len(ops) == 1:  # not part of an OR group
            segments.append(units[n][2])
            n += 1
            continue
        options = [" ".join(units[k][2] for k in range(a, b + 1)) for a, b in ops]
        source = text[units[ops[0][0]][0]:units[last][1]]
        kinds = {_is_code(o) for o in options}
        if text_only or kinds == {True}:
            codes.append((options, source))
        elif kinds == {False}:
            segments.append(options)
        else:
            ignored.append(Ignored("OR", source, "OR between a code and a word is not supported", "or"))
            segments += options
        n = last + 1
    return segments, codes, ignored


def _variants(segments: list[str | list[str]]) -> list[str]:
    """Every way of choosing one alternative from each OR group (at most MAX_ALTERNATIVES)."""
    out = [""]
    for seg in segments:
        options = [seg] if isinstance(seg, str) else seg
        out = [f"{v} {o}".strip() for v in out for o in options][:MAX_ALTERNATIVES]
    return out


def _dedupe(tokens: list[str]) -> list[str]:
    return list(dict.fromkeys(tokens))


def split_codes(query: str) -> tuple[list[str], list[str]]:
    """Split a query into (required code tokens, other word tokens), normalised."""
    required: list[str] = []
    for phrase in QUOTED.findall(query):
        required += normalize(phrase).split()
    words = normalize(QUOTED.sub(" ", query)).split()
    required += [t for t in words if any(c.isdigit() for c in t)]
    optional = [t for t in words if not any(c.isdigit() for c in t) and len(t) >= 2]
    return _dedupe(required), _dedupe(optional)


def not_places(text: str, words: list[str]) -> list[str]:
    """The boost words that were typed only as ordinary words (see places.may_be_place)."""
    typed: dict[str, bool] = {}  # word -> typed somewhere as a possible place name
    for tok in QUOTED.sub(" ", text).split():
        tok = tok.strip(",.;:!?()")
        for w in normalize(tok).split():
            typed[w] = typed.get(w, False) or may_be_place(tok)
    return [w for w in words if w in typed and not typed[w]]


def has_name(store, words: list[str], forms: dict[str, list[str]] | None = None) -> bool:
    """Do some folder, place or tag names contain all these words (or forms of them)?"""
    forms = forms or {}
    alts = [{w, *forms.get(w, [])} for w in words]
    return any(all(a & set(f"{tags} {names}".split()) for a in alts)
               for tags, names in store.word_matches(sorted(set().union(*alts))).values())


def word_forms(index, words: list[str]) -> dict[str, list[str]]:
    """word -> other forms of it in the name vocabulary (only words that have some)."""
    out: dict[str, list[str]] = {}
    if index is None:
        return out
    for w in words:
        if len(w) >= 3 and w.isalpha() and w not in STOPWORDS:
            found = index.match(w) - {w}
            if found:
                out[w] = sorted(found)
    return out


def _geocoder(store):
    if store is None:
        return None
    from .geo import geocoder

    g = geocoder(store.data_dir)
    return g if g.available() else None


def _name_index(store):
    if store is None:
        return None
    try:
        return morph.name_index(store)
    except Exception as e:  # word endings are a help, never a reason to fail a search
        morph.log.warning("word-form matching unavailable: %s", e)
        return None


def _person_names(store):
    if store is None:
        return None
    from .persons import PersonNames

    try:
        names = PersonNames.load(store)
    except Exception as e:  # e.g. an index without the people table yet
        morph.log.warning("person names unavailable: %s", e)
        return None
    return names if names.first else None


def default_translate(text: str, lang: str) -> str:
    if lang in ("fi", "sv"):
        from .translate import to_english

        return to_english(text, lang)
    return text


def interpret(text: str, store=None, *, lang: str | None = None, text_only: bool = False, use_dates: bool = True,
              today: date | None = None, probable: bool = False, unlocated: bool = False,
              translate: Callable[[str, str], str] = default_translate) -> Query:
    """Turn a typed query into a Query. `store` is used to tell names (folders,
    places, tags) from visual things; without it, negated words are visual. `lang`: "auto"
    (detected), "fi", "sv" or "en" as chosen; None: English, not translated, and words still
    match Finnish forms of names."""
    chosen = lang
    lang = lang or "en"
    if lang == "auto":
        lang = detect_language(text)
    q = Query(lang=lang)
    items: list[Cond] = []
    nots: list[Cond] = []
    # Other forms of a word (Finnish endings: "Espoossa" ~ Espoo) unless the query is said to be in
    # English or Swedish: "marine" isn't a Finnish word, its "forms" would be guesses. A detected
    # language isn't trusted for this (one Finnish word is easily taken for English).
    index = _name_index(store) if chosen not in ("en", "sv") else None
    persons = _person_names(store) if not text_only else None

    rest, negs = split_negations(text)
    for neg in negs:
        toks = [t for t in normalize(neg.term).split() if t not in STOPWORDS]
        who = persons.find(neg.term) if persons and not neg.quoted else []
        if who and not who[0].rest:  # the whole negated term is a name: "ilman Venlaa"
            f = who[0]
            nots.append(Not(item=Person(person_ids=f.person_ids, names=f.names, match="any", groups=f.groups,
                                        probable=probable, term=neg.term, labels=f.labels),
                            source=neg.source))
        elif not toks:
            q.ignored.append(Ignored(neg.term, neg.source, "too common a word to filter on"))
        elif neg.quoted or text_only or any(c.isdigit() for t in toks for c in t):
            nots.append(Not(item=Text(tokens=toks, term=neg.term), source=neg.source))
        elif store is not None and has_name(store, toks, forms := word_forms(index, toks)):
            q.forms.update(forms)
            nots.append(Not(item=Name(words=toks, term=neg.term), source=neg.source))
        else:
            meaning = translate(neg.term, lang).strip(" .").lower()
            nots.append(Not(item=LooksLike(text=meaning, term=neg.term), source=neg.source))

    cameras = [Camera(match=m.group(1) or m.group(2), source=m.group(0)) for m in CAMERA.finditer(rest)]
    rest = re.sub(r"\s+", " ", CAMERA.sub(" ", rest)).strip()

    if use_dates:
        parsed = parse_dates(rest, today)
        rest = parsed.text
        if parsed.dates:
            items.append(Date(ranges=[(a.isoformat(), b.isoformat()) for a, b in parsed.dates.ranges],
                              label=parsed.dates.label, every=parsed.dates.every))
    if cameras:
        items.append(cameras[0] if len(cameras) == 1 else Any(items=cameras))

    if persons:
        for f in persons.find(rest):
            items.append(Person(person_ids=f.person_ids, names=f.names, match=f.match, groups=f.groups,
                                probable=probable, term=f.source, source=f.source, labels=f.labels))
            rest = f.rest

    place = find_place(rest, _geocoder(store), lang) if not text_only else None
    if place:
        where = place.located
        items.append(Near(place=where.name, label=where.label, lat=where.lat, lon=where.lon, names=place.forms,
                          term=place.source, source=place.source, unlocated=unlocated))
        rest = place.rest

    segments, code_groups, ignored_ors = split_or(rest, text_only)
    q.ignored += ignored_ors
    rest = " ".join(seg if isinstance(seg, str) else " ".join(seg) for seg in segments)
    required, optional = split_codes(rest)
    if text_only:
        required, optional = _dedupe(required + optional), []
    if required:
        items.append(Text(tokens=required))
    for options, source in code_groups:  # as above: the numbers (or quoted text) must match, letters rank
        alternatives = []
        for o in options:
            codes, words = split_codes(o)
            alternatives.append(Text(tokens=codes or words, term=o.strip('"')))
            optional += [w for w in words if w not in optional] if codes else []
        items.append(Any(items=alternatives, source=source))
    q.boost = optional
    q.not_places = not_places(rest, optional)
    q.forms.update(word_forms(index, optional))
    if store is not None and required and store.sail_codes_enabled():  # a country code as OCR reads it ("NIFFIN")
        for w in optional:
            mirrored = store.mirror_variants(w)
            if mirrored:
                q.forms[w] = sorted(set(q.forms.get(w, [])) | set(mirrored))

    rest = re.sub(rf"^(?:(?:{_JOIN})\s+)+|(?:\s+(?:{_JOIN}))+$", "", rest, flags=re.IGNORECASE)  # "2716 with"
    subject = QUOTED.sub(" ", rest).strip()
    if subject and not text_only:
        variants = [v for v in (re.sub(r"\s+", " ", QUOTED.sub(" ", v)).strip() for v in _variants(segments)) if v]
        if len(variants) > 1:
            typed = " ".join(seg if isinstance(seg, str) else "(" + " or ".join(seg) + ")" for seg in segments)
            alternatives = [translate(v, lang) for v in variants]
            q.visual = Visual(" / ".join(alternatives), typed, alternatives)
        else:
            english = translate(subject, lang)
            alternatives = [english]
            if lang != "en" and len(subject.split()) == 1 and subject[:1].islower():  # see 6. above
                other = translate(subject[:1].upper() + subject[1:], lang)
                if other.lower() not in (english.lower(), subject.lower()):  # different, and translated
                    alternatives.append(other)
            if len(alternatives) > 1:
                q.visual = Visual(" / ".join(alternatives), subject, alternatives)
            else:
                q.visual = Visual(english, subject if english != subject else None)
    q.order = "relevance" if q.visual else "date"
    q.where = All(items=items + nots)
    return q
