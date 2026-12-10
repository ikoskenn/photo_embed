"""NOT in queries: parsing, and removing photos by text, by name and visually."""
import numpy as np
import pytest

from photo_embed.negation import split_negations
from photo_embed.store import Store


@pytest.mark.parametrize("query, rest, terms, sources", [
    ("girl with no sunglasses", "girl", ["sunglasses"], ["with no sunglasses"]),
    ("girl with NO sunglasses", "girl", ["sunglasses"], ["with NO sunglasses"]),
    ("Boats NOT in Espoo", "Boats", ["Espoo"], ["NOT in Espoo"]),
    ("boats without the people, sunset", "boats sunset", ["people"], ["without the people,"]),
    ("FIN-2716 -FIN-583", "FIN-2716", ["FIN-583"], ["-FIN-583"]),
    ('dog -"red ball" -cat', "dog", ["red ball", "cat"], ['-"red ball"', "-cat"]),
    ('sailing NOT "FIN 947"', "sailing", ["FIN 947"], ['NOT "FIN 947"']),
    ("tyttö ilman aurinkolaseja", "tyttö", ["aurinkolaseja"], ["ilman aurinkolaseja"]),
    ("flicka utan solglasögon", "flicka", ["solglasögon"], ["utan solglasögon"]),
    ("lapset ja ei hattuja", "lapset", ["hattuja"], ["ja ei hattuja"]),
    ("girl with no sunglasses or hats", "girl", ["sunglasses", "hats"], ["with no sunglasses or hats"] * 2),
    ("-cats or dogs", "or dogs", ["cats"], ["-cats"]),                # a minus covers one word only
    ("no or", "no or", [], []),
    ("dogs and cats", "dogs and cats", [], []),
    ("say no", "say no", [], []),                     # nothing after it: not a negation
    ("not not", "not not", [], []),
    ("FIN-2716", "FIN-2716", [], []),                 # a hyphen inside a word is not a minus
    ("- boats", "- boats", [], []),
])
def test_split_negations(query, rest, terms, sources):
    got_rest, negs = split_negations(query)
    assert got_rest == rest
    assert [n.term for n in negs] == terms
    assert [n.source for n in negs] == sources
    assert all(s in query for s in sources)          # the UI removes `source` from the query to undo


AXES = {"girl": 0, "sunglasses": 1, "boat": 2}


def vec(*weights):
    v = np.zeros(4, dtype=np.float32)
    for axis, w in weights:
        v[AXES[axis]] += w
    return v / np.linalg.norm(v)


class FakeEmbedder:
    """Text 'a with b' points between a and b; unknown words point to an unused axis."""
    key = "m"

    def embed_texts(self, texts):
        out = []
        for t in texts:
            words = t.replace(" with ", " ").split()
            parts = [(p, 1.0) for p in words if p in AXES]
            if "photo" in words:  # "a photo": a little of everything
                parts += [(p, 0.5) for p in AXES]
            out.append(vec(*parts) if parts else np.eye(4, dtype=np.float32)[3])
        return np.array(out)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "index.sqlite")
    root = s.add_root("photos", str(tmp_path / "photos"))
    ids = {}
    for name, rel, v in [
        ("girl", "home/girl.jpg", vec(("girl", 1))),
        ("girl_shades", "home/girl_shades.jpg", vec(("girl", 0.6), ("sunglasses", 0.8))),
        ("girl_espoo", "Espoo trip/girl.jpg", vec(("girl", 0.9), ("boat", 0.1))),
        ("boat", "sea/boat.jpg", vec(("boat", 1), ("girl", 0.3))),
    ]:
        ids[name] = s.upsert_image(root_id=root.id, rel_path=rel, size=1, mtime=0, content_hash=f"h-{name}")
        s.put_embedding(ids[name], "m", v)
    s.commit()
    s.ids = ids
    return s


def names(store, hits):
    back = {v: k for k, v in store.ids.items()}
    return [back[h.image_id] for h in hits]


def test_visual_not(store):
    from photo_embed.search import run_search

    emb = FakeEmbedder()
    res = run_search(store, emb, "girl with no sunglasses", 10)
    assert "girl_shades" not in names(store, res.hits)
    assert names(store, res.hidden) == ["girl_shades"] and res.hidden_total == 1
    assert [(n.term, n.kind, n.removed) for n in res.negations] == [("sunglasses", "visual", 1)]
    assert res.semantic_text == "girl"
    assert names(store, run_search(store, emb, "girl", 10).hits)[:3] == ["girl", "girl_espoo", "girl_shades"]

    # only a negation: compared against "a photo"
    res = run_search(store, emb, "-sunglasses", 10)
    assert "girl_shades" not in names(store, res.hits) and len(res.hits) == 3


def test_name_not(store):
    from photo_embed.search import run_search

    res = run_search(store, FakeEmbedder(), "girl NOT in Espoo", 10)
    assert "girl_espoo" not in names(store, res.hits)
    assert res.hidden == [] and res.negations[0].kind == "name" and res.negations[0].removed == 1


def test_text_not(store):
    from photo_embed.search import run_search

    res = run_search(store, FakeEmbedder(), "girl -photos", 10)      # stopword: nothing to filter on
    assert res.negations[0].kind == "ignored" and len(res.hits) == 4
    res = run_search(store, FakeEmbedder(), 'girl NOT "trip"', 10)   # quoted: exact text, folder names included
    assert res.negations[0].kind == "text" and "girl_espoo" not in names(store, res.hits)


def test_visual_or(store):
    from photo_embed.search import run_search

    emb = FakeEmbedder()
    res = run_search(store, emb, "sunglasses or boat", 10)
    assert res.semantic_text == "sunglasses / boat"
    assert names(store, res.hits)[:2] == ["boat", "girl_shades"]     # each one's best alternative counts
    assert names(store, run_search(store, emb, "sunglasses", 10).hits)[0] == "girl_shades"


@pytest.fixture
def rules(monkeypatch):
    """Word forms by the rules (the same results with or without Voikko installed)."""
    from photo_embed import morph

    monkeypatch.setattr(morph, "_lemmatizers", (morph.RuleLemmatizer(), None))


def test_inflected_names(store, rules):
    from photo_embed.search import run_search

    res = run_search(store, FakeEmbedder(), "girl ei Espoossa", 10)   # "not in Espoo", in Finnish
    assert "girl_espoo" not in names(store, res.hits)
    assert (res.negations[0].kind, res.negations[0].removed, res.negations[0].meaning) == ("name", 1, "espoo")
    assert res.query.forms == {"ESPOOSSA": ["ESPOO"]}

    res = run_search(store, FakeEmbedder(), "boat Espoossa", 10)      # boost: the Espoo folder first
    assert names(store, res.hits)[0] == "girl_espoo" and res.mode == "boosted"

    # the language set to English: no Finnish forms ("marine" isn't "Marina"), as typed only
    assert run_search(store, FakeEmbedder(), "boat Espoossa", 10, lang="en").query.forms == {}
    assert run_search(store, FakeEmbedder(), "boat Espoo", 10, lang="en").mode == "boosted"
    assert "espoossa (espoo)" in res.note


def test_match_hints(store, rules):
    from photo_embed.search import run_search

    res = run_search(store, FakeEmbedder(), "boat Espoossa", 10)
    first = res.hits[0]
    assert names(store, [first]) == ["girl_espoo"]
    assert first.why == [{"kind": "folder", "text": "Espoo trip", "match": ["ESPOO"]}]
    assert all(h.why == [] for h in res.hits[1:])                     # by the picture only: no hint

    res = run_search(store, FakeEmbedder(), "sunglasses or boat", 10)  # which alternative fitted best
    assert {names(store, [h])[0]: h.why[0]["text"] for h in res.hits[:2]} == {"boat": "boat",
                                                                             "girl_shades": "sunglasses"}


# ---- people (named on the People page) ---------------------------------------------------

def test_person_names_in_queries():
    from photo_embed.persons import PersonNames

    fake_voikko = {"Venlan": [("etunimi", "Venla")], "onni": [("nimisana", "onni"), ("etunimi", "Onni")],
                   "Onni": [("nimisana", "onni"), ("etunimi", "Onni")]}
    from photo_embed import morph

    p = PersonNames([(1, "Venla"), (2, "Kaisu"), (3, "Sakari Kausto"), (4, "Onni"), (5, "Sakari Virta")],
                    analyses=lambda w: fake_voikko.get(w, []), rules=morph.RuleLemmatizer())

    def find(text):
        return [(f.person_ids, f.match, f.source) for f in p.find(text)], (p.find(text) or [None])[-1]

    def groups(text):
        return [(f.groups, f.match) for f in p.find(text)]

    assert find("Venla purjehtimassa")[0] == [([1], "all", "Venla")]
    assert find("Venla purjehtimassa")[1].rest == "purjehtimassa"
    assert find("Venlan ja Kaisun kanssa")[0] == [([1, 2], "all", "Venlan ja Kaisun kanssa")]   # Kaisun: by the rules
    assert find("venla or kaisu at the beach")[0] == [([1, 2], "any", "venla or kaisu")]
    assert find("with Venla in Hanko")[0] == [([1], "all", "with Venla")]
    assert find("Venla's birthday")[0][0][0] == [1]
    assert find("Sakari Kauston kanssa")[0] == [([3], "all", "Sakari Kauston kanssa")]       # the full name
    assert groups("Sakari") == [([[3, 5]], "all")]                                           # either Sakari
    assert groups("Sakari ja Venla") == [([[3, 5], [1]], "all")]                             # either Sakari, and Venla
    assert groups("Sakari tai Venla") == [([[3, 5], [1]], "any")]
    assert find("onni")[0] == [] and find("Onni")[0] == [([4], "all", "Onni")]                # also a word
    assert find("Venla Kaisu")[0] == [([1, 2], "all", "Venla Kaisu")]                           # next to each other: both
    assert find("Kaisu tai Venla Onni tai Sakari Virta")[0] == [([2, 1], "any", "Kaisu tai Venla"),
                                                                ([4, 5], "any", "Onni tai Sakari Virta")]
    assert find("Kaisu tai Venla Onni")[0] == [([2, 1], "any", "Kaisu tai Venla"), ([4], "all", "Onni")]
    assert find("Onni Kaisu tai Venla")[0] == [([4], "all", "Onni"), ([2, 1], "any", "Kaisu tai Venla")]
    assert find("Kaisu tai Venla Onni")[1].rest == ""
    assert find("boats at sunset")[0] == []


@pytest.fixture
def people(store):
    """girl_espoo and boat show Anna; girl_shades shows Anna and Ben."""
    from photo_embed import faces

    v = np.zeros(512, dtype=np.float32)
    v[0] = 1
    anna, ben = store.person_id("Anna"), store.person_id("Ben")
    for name, who in [("girl_espoo", [anna]), ("boat", [anna]), ("girl_shades", [anna, ben])]:
        ids = store.put_faces(f"h-{name}", faces.MODEL, [((0.1 * k, 0.1, 0.2, 0.2), 0.9, v) for k in range(len(who))])
        for fid, pid in zip(ids, who):
            store.label_faces([fid], "named", pid)
    store.commit()
    return anna, ben


def test_person_search(store, people, rules):
    from photo_embed.search import run_search

    res = run_search(store, FakeEmbedder(), "Anna", 10)
    assert sorted(names(store, res.hits)) == ["boat", "girl_espoo", "girl_shades"]
    assert res.people == [dict(names=["Anna"], match="all", label="Anna", found=3, source="Anna", probable=False,
                               probable_found=0)]
    shades = next(h for h in res.hits if names(store, [h]) == ["girl_shades"])
    assert shades.why[0] == {"kind": "person", "text": "Anna, Ben", "match": ["Anna"]}

    res = run_search(store, FakeEmbedder(), "Anna and Ben", 10)
    assert names(store, res.hits) == ["girl_shades"]
    res = run_search(store, FakeEmbedder(), "Anna or Ben boat", 10)            # visual ranking among them
    assert names(store, res.hits)[0] == "boat" and len(res.hits) == 3
    res = run_search(store, FakeEmbedder(), "girl not Ben", 10)                 # NOT: only named faces count
    assert "girl_shades" not in names(store, res.hits) and "girl" in names(store, res.hits)
    assert [(n.kind, n.removed) for n in res.negations] == [("person", 1)]
    assert run_search(store, FakeEmbedder(), "Cecilia", 10).people == []        # not a name given: not a person
    other = store.person_id("Anna B")                                           # two Annas: "Anna" is either
    v = np.zeros(512, dtype=np.float32)
    store.label_faces(store.put_faces("h-girl", "buffalo_l", [((0.5, 0.1, 0.2, 0.2), 0.9, v)]), "named", other)
    store.commit()
    res = run_search(store, FakeEmbedder(), "Anna", 10)
    assert len(res.hits) == 4 and res.people[0]["label"] == "Anna or Anna B"
    assert names(store, run_search(store, FakeEmbedder(), "Anna and Ben", 10).hits) == ["girl_shades"]
    res = run_search(store, FakeEmbedder(), "Anna B or Ben Anna", 10)          # (Anna B or Ben) and (either Anna)
    assert sorted(names(store, res.hits)) == ["girl", "girl_shades"] and len(res.people) == 2  # not all 4
    assert store.photo(store.ids["girl_shades"])["people"] == [dict(id=people[0], name="Anna"),
                                                                dict(id=people[1], name="Ben")]


def test_probably(store, people, rules):
    """An unnamed face very like Anna's counts only with probable=True, and is marked with "?"."""
    from photo_embed import faces
    from photo_embed.search import run_search

    v = np.zeros(512, dtype=np.float32)
    v[0] = 1                                                     # the same as Anna's faces
    w = np.zeros(512, dtype=np.float32)
    w[1] = 1                                                     # nobody named
    store.put_faces("h-girl", faces.MODEL, [((0.1, 0.1, 0.2, 0.2), 0.9, v), ((0.5, 0.1, 0.2, 0.2), 0.9, w)])
    store.commit()
    assert "girl" not in names(store, run_search(store, FakeEmbedder(), "Anna", 10).hits)
    res = run_search(store, FakeEmbedder(), "Anna", 10, probable=True)
    girl = next(h for h in res.hits if names(store, [h]) == ["girl"])
    assert girl.why[0]["text"] == "Anna?" and res.people[0]["probable_found"] == 1
    assert "girl" not in names(store, run_search(store, FakeEmbedder(), "not Anna", 10, probable=True).hits)
    fid = store.conn.execute("SELECT id FROM faces WHERE content_hash = 'h-girl' AND x = 0.1").fetchone()[0]
    store.label_faces([fid], "named", people[1])                 # named Ben, then cleared: only Ben is refused
    store.label_faces([fid], None)
    store.commit()
    assert "girl" in names(store, run_search(store, FakeEmbedder(), "Anna", 10, probable=True).hits)
    store.label_faces([fid], "named", people[0])
    store.label_faces([fid], None)                               # taken away from Anna: not "probably Anna"
    store.commit()
    assert "girl" not in names(store, run_search(store, FakeEmbedder(), "Anna", 10, probable=True).hits)


def test_probably_in_chunks(store, people):
    from photo_embed import faces
    from photo_embed.people import compute_probable

    v = np.zeros(512, dtype=np.float32)
    v[0] = 1
    store.put_faces("h-girl", faces.MODEL, [((0.1 * k, 0.1, 0.1, 0.1), 0.9, v) for k in range(5)])
    store.commit()
    assert compute_probable(store, chunk=2).by_hash == compute_probable(store).by_hash == {"h-girl": {people[0]: 1.0}}


def test_numbers_inside_longer_numbers(store):
    """OCR adds digits (the other side of a sail, a neighbouring boat): "30587" also finds "030587"."""
    from photo_embed.search import run_search

    for name, text in [("girl", "FIN 30587"), ("boat", "PIN 030587"), ("girl_espoo", "FIN 13058799"),
                       ("girl_shades", "FIN 2716")]:
        store.put_ocr(store.ids[name], "test", [[text, 1.0]], text)
    store.commit()
    assert store.number_variants("30587") == ["030587"]                     # 13058799: 3 digits more, too many
    res = run_search(store, FakeEmbedder(), "30587", 10)
    assert names(store, res.hits) == ["girl", "boat"]                        # exact first
    assert "1 of them inside a longer number: 030587" in res.note
    assert res.hits[1].why[0]["match"] == ["030587"]
    assert store.number_variants("271") == ["2716"]                          # 3 digits: one more at most
    assert store.number_variants("11") == [] and store.number_variants("FIN") == []
    res = run_search(store, FakeEmbedder(), "girl -30587", 10)               # NOT: exact only
    assert "girl" not in names(store, res.hits) and "boat" in names(store, res.hits)


def test_mirrored_country_code(store):
    """An optimist sail seen through: "FIN" with its mirror image in front ("NIF" misread: MITFIN)."""
    from photo_embed.search import run_search

    for name, text in [("girl", "MITFIN 2716"), ("boat", "SWE 2716"), ("girl_espoo", "DELFIN 2716")]:
        store.put_ocr(store.ids[name], "test", [[text, 1.0]], text)
    store.commit()
    assert store.mirror_variants("FIN") == ["MITFIN"]                      # DELFIN: middle letter differs
    assert run_search(store, FakeEmbedder(), '"FIN 2716"', 10).hits == []     # the setting is off by default
    store.set_sail_codes(True)
    res = run_search(store, FakeEmbedder(), "FIN 2716", 10)
    assert names(store, res.hits)[0] == "girl"                              # the country code counts first
    assert "MITFIN" in res.hits[0].why[0]["match"]
    assert set(names(store, run_search(store, FakeEmbedder(), '"FIN 2716"', 10).hits)) == {"girl"}


# ---- refining results: facets -----------------------------------------------------------

def test_facets(store, people, rules):
    from photo_embed.facets import Refine, town
    from photo_embed.search import run_search

    for name, taken, place in [("girl", "2023-05-01 10:00:00", "Niittykumpu (near Espoo), Uusimaa, Finland"),
                               ("girl_shades", "2024-07-02 10:00:00", "Lohja, Uusimaa, Finland"),
                               ("girl_espoo", "2024-07-20 10:00:00", "Laajalahti (near Espoo), Uusimaa, Finland"),
                               ("boat", "2024-08-01 10:00:00", None)]:
        store.conn.execute("UPDATE images SET taken_at = ?, place = ? WHERE id = ?", (taken, place, store.ids[name]))
    store.commit()
    assert town("30 km from Kittilä, Lapland, Finland") == "Kittilä, Finland"

    res = run_search(store, FakeEmbedder(), "Anna", 10)  # a person: every photo with her counts
    f = res.facets
    assert f["scope"] == "matching" and f["total"] == 3 and f["undated"] == 0
    assert f["months"] == [dict(month="2024-07", count=2), dict(month="2024-08", count=1)]
    assert [(p["name"], p["count"]) for p in f["people"]] == [("Anna", 3), ("Ben", 1)]
    assert f["places"] == [dict(name="Espoo, Finland", count=1), dict(name="Lohja, Finland", count=1)]
    assert f["no_place"] == 1
    assert {x["label"]: x["count"] for x in f["folders"]} == {"Espoo trip": 1, "home": 1, "sea": 1}

    def refined(**kw):
        r = run_search(store, FakeEmbedder(), "Anna", 10, refine=Refine(**kw))
        return sorted(names(store, r.hits)), r.facets["total"]

    assert refined(period="2024-07") == (["girl_espoo", "girl_shades"], 2)
    assert refined(period="2024", people=[people[1]]) == (["girl_shades"], 1)       # and Ben
    assert refined(places=["Espoo, Finland", "Lohja, Finland"]) == (["girl_espoo", "girl_shades"], 2)  # any
    assert refined(folders=["photos/sea"]) == (["boat"], 1)
    assert refined(period="2022") == ([], 0)

    res = run_search(store, FakeEmbedder(), "girl", 2)  # by looks only: the results shown
    assert res.facets["scope"] == "shown" and res.facets["total"] == 2
    res = run_search(store, FakeEmbedder(), "girl", 10, refine=Refine(period="2024"))
    assert res.facets["scope"] == "shown" and "girl" not in names(store, res.hits)
    with pytest.raises(ValueError):
        Refine(period="last summer")


def test_groups_in_queries():
    from photo_embed import morph
    from photo_embed.persons import PersonNames
    from photo_embed.query import Person

    p = PersonNames([(1, "Venla"), (2, "Eino K."), (3, "Ronja"), (4, "Oskar")],
                    analyses=lambda w: [("nimisana", "purjehdus")] if w.lower().startswith("purjehdu") else [],
                    rules=morph.RuleLemmatizer(), groups={"purjehdus": [1, 2, 3], "futis": [4], "Sailing Club": [2]})

    def found(text):
        return [(f.groups, f.match, f.labels, f.source) for f in p.find(text)]

    assert found("Purjehdus") == [([[1, 2, 3]], "all", ["purjehdus"], "Purjehdus")]
    assert found("purjehdus") == []                                    # lowercase: the ordinary word (sailing)
    assert found("futis") == []                                        # groups always need a capital
    assert found("Futiksen kanssa")[0][:3] == ([[4]], "all", ["futis"])
    assert found("Venla ja Purjehdus")[0][:3] == ([[1], [2, 3]], "all", [None, "purjehdus"])  # someone besides Venla
    assert found("Venla tai Purjehdus")[0][:3] == ([[1], [1, 2, 3]], "any", [None, "purjehdus"])
    assert found("with the Sailing Club")[0][0] == [[2]]                # a group of several words
    f = p.find("Venla ja Purjehdus")[0]
    assert Person(person_ids=f.person_ids, names=f.names, match=f.match, groups=f.groups,
                  labels=f.labels).label() == "Venla and someone from purjehdus"


def test_group_search_and_refine(store, people, rules):
    from photo_embed.facets import Refine
    from photo_embed.search import run_search

    anna, ben = people
    store.update_person(anna, groups=["sailing"])
    store.update_person(ben, groups=["Sailing", "school"])
    store.commit()
    res = run_search(store, FakeEmbedder(), "Sailing", 10)
    assert sorted(names(store, res.hits)) == ["boat", "girl_espoo", "girl_shades"]
    assert res.people[0]["label"] == "someone from sailing"
    assert names(store, run_search(store, FakeEmbedder(), "Anna ja Sailing", 10).hits) == ["girl_shades"]
    assert run_search(store, FakeEmbedder(), "sailing", 10).people == []          # lowercase: by looks

    res = run_search(store, FakeEmbedder(), "Anna", 10)
    assert res.facets["groups"] == [dict(name="sailing", count=3, people=2), dict(name="school", count=1, people=1)]
    res = run_search(store, FakeEmbedder(), "Anna", 10, refine=Refine(people=[anna], groups=["Sailing"]))
    assert names(store, res.hits) == ["girl_shades"]                             # someone besides Anna
    assert res.facets["groups"][0] == dict(name="sailing", count=1, people=2)
    assert Refine.from_json(Refine(groups=["school"]).to_json()).groups == ["school"]
