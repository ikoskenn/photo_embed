"""The search format (query.py), the rule interpreter (interpret.py), and searching from a format."""
from datetime import date

import pytest

from photo_embed.interpret import interpret, split_or
from photo_embed.query import (All, Any, Camera, Date, LooksLike, Name, Not, Query, Text, Visual, from_json,
                               to_json, walk)

TODAY = date(2026, 12, 8)


def no_translate(text, lang):
    return {"tyttö": "girl", "aurinkolaseja": "sunglasses"}.get(text, text)


def test_round_trip():
    q = Query(visual=Visual("girl", "tyttö"), boost=["TYTTÖ"], where=All(items=[
        Date(ranges=[("2025-06-01", "2025-09-01")], label="summer 2025"),
        Any(items=[Text(tokens=["FIN", "583"]), Text(tokens=["FIN", "947"])]),
        Not(item=Name(words=["ESPOO"], term="Espoo"), source="NOT in Espoo"),
        Not(item=LooksLike(text="sunglasses", term="aurinkolaseja"), source="ilman aurinkolaseja"),
    ]))
    data = to_json(q)
    assert data["v"] == 1 and data["where"]["items"][1]["type"] == "any"
    assert from_json(data) == q
    assert [type(c).__name__ for c in walk(q.where)] == ["All", "Date", "Any", "Text", "Text", "Not", "Name",
                                                         "Not", "LooksLike"]


@pytest.mark.parametrize("data", [
    {"v": 2, "where": {"type": "all"}},
    {"v": 1, "where": {"type": "telepathy"}},
    {"v": 1, "where": {"type": "all", "items": [{"type": "camera"}]}},      # missing field
    {"v": 1, "where": {"type": "not", "item": "x"}},
    {"v": 1, "order": "random"},
])
def test_from_json_rejects(data):
    with pytest.raises(ValueError):
        from_json(data)


def test_interpret_rules():
    q = interpret('tyttö ilman aurinkolaseja kesällä 2025 camera:R5 -"FIN 583"', lang="fi", today=TODAY,
                  translate=no_translate)
    assert q.visual == Visual("girl", "tyttö") and q.order == "relevance" and q.boost == ["TYTTÖ"]
    date_, camera, sunglasses, fin = q.where.items
    assert date_ == Date(ranges=[("2025-06-01", "2025-09-01")], label=date_.label)
    assert camera == Camera(match="R5", source="camera:R5")
    assert sunglasses == Not(item=LooksLike(text="sunglasses", term="aurinkolaseja"), source="ilman aurinkolaseja")
    assert fin == Not(item=Text(tokens=["FIN", "583"], term="FIN 583"), source='-"FIN 583"')

    q = interpret("FIN 2716 boats", today=TODAY)
    assert q.where.items == [Text(tokens=["2716"])] and q.boost == ["FIN", "BOATS"] and q.visual.text == "FIN 2716 boats"
    q = interpret("last summer", today=TODAY)
    assert q.visual is None and q.order == "date"
    q = interpret("army FIN", text_only=True, today=TODAY)
    assert q.visual is None and q.where.items == [Text(tokens=["ARMY", "FIN"])]
    q = interpret("camera:z8 camera:R5")
    assert q.where.items == [Any(items=[Camera(match="z8", source="camera:z8"), Camera(match="R5", source="camera:R5")])]
    q = interpret("girl -photos")
    assert q.where.items == [] and q.ignored[0].term == "photos"


def test_execute_any_from_json(tmp_path):
    """Conditions the parser doesn't produce yet (OR) already work when given as a format."""
    import numpy as np

    from photo_embed.search import execute
    from photo_embed.store import Store

    class Emb:
        key = "m"

        def embed_texts(self, texts):
            return np.array([[1, 0]] * len(texts), dtype=np.float32)

    store = Store(tmp_path / "index.sqlite")
    root = store.add_root("photos", str(tmp_path / "photos"))
    ids = {}
    for n, folder in enumerate(["FIN 583 race", "FIN 947 race", "FIN 2716 race"]):
        ids[folder] = store.upsert_image(root_id=root.id, rel_path=f"{folder}/a.jpg", size=1, mtime=0,
                                         content_hash=f"h{n}")
        store.put_embedding(ids[folder], "m", np.array([1, 0], dtype=np.float32))
    store.commit()
    q = from_json({"v": 1, "visual": {"text": "boats"}, "where": {"type": "any", "items": [
        {"type": "text", "tokens": ["FIN", "583"]}, {"type": "text", "tokens": ["FIN", "947"]}]}})
    assert {h.image_id for h in execute(store, Emb(), q, 10).hits} == {ids["FIN 583 race"], ids["FIN 947 race"]}
    q.where = All(items=[Not(item=Text(tokens=["583"]))])
    assert {h.image_id for h in execute(store, Emb(), q, 10).hits} == {ids["FIN 947 race"], ids["FIN 2716 race"]}


@pytest.mark.parametrize("text, segments, codes", [
    ("FIN-2716 with FIN-583 OR FIN-947", ["FIN-2716", "with"], [["FIN-583", "FIN-947"]]),
    ("FIN 583 OR FIN 947", [], [["FIN 583", "FIN 947"]]),           # letters stay with their numbers
    ("in 2716 or 947", ["in"], [["2716", "947"]]),                  # ...but not "in"
    ('"FIN 947" OR "FIN 583" race', ["race"], [['"FIN 947"', '"FIN 583"']]),
    ("sunset boats OR ships", ["sunset", ["boats", "ships"]], []),
    ("cats or dogs or birds", [["cats", "dogs", "birds"]], []),
    ("(red boat) or (blue car) sunset", [["red boat", "blue car"], "sunset"], []),
    ("(boats or ships) sunset", [["boats", "ships"], "sunset"], []),
    ("sunset (FIN 583 or FIN 947)", ["sunset"], [["FIN 583", "FIN 947"]]),
    ("veneet tai laivat", [["veneet", "laivat"]], []),
    ("or boats", ["boats"], []),
    ("boats or", ["boats"], []),
    ("a (b c", ["a", "b", "c"], []),                                # unmatched paren ignored
])
def test_split_or(text, segments, codes):
    got_segments, got_codes, ignored = split_or(text)
    assert got_segments == segments and [c for c, _ in got_codes] == codes and not ignored


def test_interpret_or():
    q = interpret("FIN-2716 with FIN-583 OR FIN-947")
    assert q.where.items == [Text(tokens=["2716"]), Any(items=[Text(tokens=["583"], term="FIN-583"),
                                                               Text(tokens=["947"], term="FIN-947")],
                                                        source="FIN-583 OR FIN-947")]
    assert "FIN" in q.boost and q.visual.text == "FIN-2716"                 # no stray "with"
    q = interpret("koira tai kissa rannalla", lang="fi",
                  translate=lambda t, lang: {"koira rannalla": "dog on the beach",
                                             "kissa rannalla": "cat on the beach"}.get(t, t))
    assert q.visual.alternatives == ["dog on the beach", "cat on the beach"]
    assert q.visual.original == "(koira or kissa) rannalla"
    q = interpret("boats or 2716")
    assert q.ignored[0].what == "or" and q.where.items == [Text(tokens=["2716"])]
    q = interpret("girl with no sunglasses or hats")
    assert [c.item.term for c in q.where.items] == ["sunglasses", "hats"] and q.visual.text == "girl"


def test_auto_language_and_single_words():
    from photo_embed.lang import detect

    finnish = {"kännykkä", "paraati", "lapset", "rannalla", "tyttö", "ilman", "aurinkolaseja", "regatta"}
    spell = lambda w: w.lower() in finnish                                  # noqa: E731
    assert [detect(q, spell) for q in ["kännykkä", "lapset rannalla", "girl with no sunglasses", "boats at sunset",
                                       "FIN-2716", "båtar i solnedgång", "flicka utan solglasögon",
                                       "kids on a regatta", "kännykkä 2025"]] == \
        ["fi", "fi", "en", "en", "en", "sv", "sv", "en", "fi"]
    assert detect("veneitä", None) in ("fi", "en")                          # no analyzer needed to run

    words = {"kännykkä": "mobile", "Kännykkä": "Cell phone", "paraati": "parade", "Paraati": "Parade"}
    translate = lambda t, lang: words.get(t, t)                             # noqa: E731
    q = interpret("kännykkä", lang="fi", translate=translate)
    assert q.visual.alternatives == ["mobile", "Cell phone"] and q.visual.original == "kännykkä"
    q = interpret("paraati", lang="fi", translate=translate)
    assert q.visual == Visual("parade", "paraati") and q.lang == "fi"
    assert to_json(interpret("paraati", lang="fi", translate=translate))["lang"] == "fi"


def test_ordinary_words_are_not_place_names():
    from photo_embed.interpret import not_places

    words = ["BOATS", "HANKO"]
    assert not_places("boats hanko", words) == ["BOATS", "HANKO"]
    assert not_places("boats Hanko", words) == ["BOATS"]           # capitalised: may be the place
    assert not_places("hanko in Hanko", ["HANKO"]) == []           # typed both ways: the capital wins
    assert not_places('boats "hanko"', ["BOATS"]) == ["BOATS"]     # quoted text is a code, not a word



def _fake_repo(cache, name, snapshots):
    """A Hugging Face cache entry: {ref: (commit, [files])}."""
    repo = cache / f"models--{name.replace('/', '--')}"
    for ref, (commit, files) in snapshots.items():
        (repo / "refs" / ref).parent.mkdir(parents=True, exist_ok=True)
        (repo / "refs" / ref).write_text(commit)
        for f in files:
            (repo / "snapshots" / commit).mkdir(parents=True, exist_ok=True)
            (repo / "snapshots" / commit / f).write_text("x")
    return repo


def test_translation_safetensors_in_cache(tmp_path, monkeypatch):
    from photo_embed import config, translate

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    name = "Helsinki-NLP/opus-mt-fi-en"
    repo = _fake_repo(tmp_path, name, {"main": ("aaa", ["config.json", "pytorch_model.bin"])})
    assert translate._cached_safetensors(name) is None
    assert not config.is_cached(name)          # only the old .bin: stay online to fetch the copy
    _fake_repo(tmp_path, name, {"refs/pr/3": ("bbb", ["model.safetensors"])})
    assert translate._cached_safetensors(name) == repo / "snapshots/bbb/model.safetensors"
    assert config.is_cached(name)
    _fake_repo(tmp_path, name, {"main": ("ccc", ["model.safetensors"])})
    assert translate._cached_safetensors(name) == repo / "snapshots/ccc/model.safetensors"


def test_translation_model_load_order(monkeypatch):
    from photo_embed import translate

    calls = []

    class Model:
        @classmethod
        def from_pretrained(cls, name, **kw):
            calls.append(kw)
            if kw.get("use_safetensors") and fail:
                raise OSError("no model.safetensors")
            return cls

    monkeypatch.setattr(translate, "_cached_safetensors", lambda name: None)
    fail = False
    assert translate._load_model(Model, "m") is Model and calls == [{"use_safetensors": True}]
    calls.clear(); fail = True
    assert translate._load_model(Model, "m") is Model and calls == [{"use_safetensors": True}, {}]
    calls.clear()
    monkeypatch.setattr(translate, "_cached_safetensors", lambda name: "st")
    monkeypatch.setattr(translate, "_from_safetensors", lambda cls, name, path: "from-cache")
    assert translate._load_model(Model, "m") == "from-cache" and calls == []
