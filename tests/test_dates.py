from datetime import date

import pytest

from photo_embed.dates import date_from_path, parse

TODAY = date(2026, 12, 7)  # a Monday


def rng(q):
    p = parse(q, TODAY)
    return p.text, [(a.isoformat(), b.isoformat()) for a, b in p.dates.ranges]


@pytest.mark.parametrize("query, text, ranges", [
    # the motivating example and months
    ("sailing photos from last October", "sailing photos", [("2026-10-01", "2026-11-01")]),
    ("October", "", [("2026-10-01", "2026-11-01")]),
    ("December", "", [("2026-12-01", "2027-01-01")]),            # current month: has begun
    ("last December", "", [("2025-12-01", "2026-01-01")]),       # most recent *ended*
    ("boats in June 2025", "boats", [("2025-06-01", "2025-07-01")]),
    ("viime lokakuussa purjeveneet", "purjeveneet", [("2026-10-01", "2026-11-01")]),
    ("kesäkuu 2025", "", [("2025-06-01", "2025-07-01")]),
    ("båtar i oktober", "båtar", [("2026-10-01", "2026-11-01")]),
    ("may 2025 regatta", "regatta", [("2025-05-01", "2025-06-01")]),
    ("sept 2024", "", [("2024-09-01", "2024-10-01")]),
    ("regatta in March", "regatta", [("2026-03-01", "2026-04-01")]),
    ("photos from may", "photos", [("2026-05-01", "2026-06-01")]),
    ("colors in the fall", "colors", [("2026-09-01", "2026-12-01")]),
    # several dates: any of them; a shared year belongs to both; joining words go
    ("June or August 2025", "", [("2025-06-01", "2025-07-01"), ("2025-08-01", "2025-09-01")]),
    ("boats june and july 2024", "boats", [("2024-06-01", "2024-07-01"), ("2024-07-01", "2024-08-01")]),
    ("kesä 2024 tai 2025", "", [("2024-06-01", "2024-09-01"), ("2025-01-01", "2026-01-01")]),  # "tai" is not "ta i"
    ("juni eller juli 2025", "", [("2025-06-01", "2025-07-01"), ("2025-07-01", "2025-08-01")]),
    ("cats and dogs 2024", "cats and dogs", [("2024-01-01", "2025-01-01")]),
    # seasons
    ("summer 2025", "", [("2025-06-01", "2025-09-01")]),
    ("kesällä 2025 purjevene", "purjevene", [("2025-06-01", "2025-09-01")]),
    ("last summer", "", [("2026-06-01", "2026-09-01")]),
    ("viime kesänä", "", [("2026-06-01", "2026-09-01")]),
    ("winter 2025", "", [("2024-12-01", "2025-03-01")]),
    ("winter", "", [("2026-12-01", "2027-03-01")]),              # began 1 Dec 2026
    ("last winter", "", [("2025-12-01", "2026-03-01")]),
    ("i somras", "", [("2026-06-01", "2026-09-01")]),
    ("talvella 2024 jäällä", "jäällä", [("2023-12-01", "2024-03-01")]),
    # years
    ("FIN 2716 2024", "FIN 2716", [("2024-01-01", "2025-01-01")]),
    ("vuonna 2024", "", [("2024-01-01", "2025-01-01")]),
    ("2023-2025 regatta", "regatta", [("2023-01-01", "2026-01-01")]),
    ("this year", "", [("2026-01-01", "2027-01-01")]),
    ("viime vuonna", "", [("2025-01-01", "2026-01-01")]),
    ("i fjol", "", [("2025-01-01", "2026-01-01")]),
    # explicit dates
    ("2025-06-01..2025-06-15 start", "start", [("2025-06-01", "2025-06-16")]),
    ("2025-06-02", "", [("2025-06-02", "2025-06-03")]),
    ("2.6.2025", "", [("2025-06-02", "2025-06-03")]),
    ("2025-06", "", [("2025-06-01", "2025-07-01")]),
    # relative
    ("today", "", [("2026-12-07", "2026-12-08")]),
    ("eilen", "", [("2026-12-06", "2026-12-07")]),
    ("last week", "", [("2026-11-30", "2026-12-07")]),
    ("last month", "", [("2026-11-01", "2026-12-01")]),
    ("last 30 days", "", [("2026-11-08", "2026-12-08")]),
    ("viimeiset 3 kuukautta", "", [("2026-09-08", "2026-12-08")]),
])
def test_parse(query, text, ranges):
    assert rng(query) == (text, ranges)


@pytest.mark.parametrize("query", [
    "FRA 2015",            # sail number, not a year
    '"2015"',              # quoted: literal text
    "elokuva",             # Finnish "film", not August
    "kesäkuva",            # "summer picture": a word, not the season
    "may the wind",        # "may" without context
    "vår båt",             # Swedish "our boat"
    "fall colors",         # "fall" without context
    "FIN 2716",
    "boat 3000",           # implausible year
    "jan and anna",        # name, not January
    "people march",        # verb
    "mars rover",
])
def test_not_dates(query):
    p = parse(query, TODAY)
    assert not p.dates, (query, p.dates.labels)
    assert p.text == query


def test_labels():
    assert parse("last October", TODAY).dates.label == "Oct 2026"
    assert parse("winter 2025", TODAY).dates.label == "winter (Dec 2024 – Feb 2025)"
    assert parse("summer 2025", TODAY).dates.label == "summer (Jun–Aug 2025)"


@pytest.mark.parametrize("path, expected", [
    ("Trip/IMG_20250602_123456.jpg", "2025-06-02"),
    ("2025-06-02 Hanko/DSC_0001.jpg", "2025-06-02"),
    ("EM Turkki/20250602 2025Europti -mc-30694.jpg", "2025-06-02"),
    ("Majakka-regatta (Zoom8) 2026/001_1B3A0295.jpg", None),
    ("x/20251399.jpg", None),
    ("Pictures/2011 10 15 Hääkuvat/DSC_0001.JPG", "2011-10-15"),
    ("Pictures/2012_03_03/IMG_1.jpg", "2012-03-03"),
    ("x/2011-10 15.jpg", None),              # mixed separators: not a date
])
def test_date_from_path(path, expected):
    assert date_from_path(path) == expected


@pytest.mark.parametrize("query, text, every, label", [
    ("any October", "", [([10], None)], "Oct, any year"),
    ("boats every October", "boats", [([10], None)], "Oct, any year"),
    ("Octobers", "", [([10], None)], "Oct, any year"),
    ("every May", "", [([5], None)], "May, any year"),
    ("joka lokakuu", "", [([10], None)], "Oct, any year"),
    ("kaikki lokakuut", "", [([10], None)], "Oct, any year"),
    ("lokakuisin veneitä", "veneitä", [([10], None)], "Oct, any year"),
    ("lokakuinen veneretki", "veneretki", [([10], None)], "Oct, any year"),       # -inen and its forms
    ("lokakuiset veneretket", "veneretket", [([10], None)], "Oct, any year"),
    ("lokakuisena päivänä", "päivänä", [([10], None)], "Oct, any year"),
    ("kesäkuinen ilta", "ilta", [([6], None)], "Jun, any year"),
    ("varje oktober", "", [([10], None)], "Oct, any year"),
    ("every summer", "", [([6, 7, 8], None)], "summer (Jun–Aug), any year"),
    ("kesäisin mökillä", "mökillä", [([6, 7, 8], None)], "summer (Jun–Aug), any year"),
    ("joka kesä", "", [([6, 7, 8], None)], "summer (Jun–Aug), any year"),
    ("October 2020-2026", "", [([10], [2020, 2026])], "Oct 2020–2026"),
    ("kesäisin 2020–2024", "", [([6, 7, 8], [2020, 2024])], "summer (Jun–Aug) 2020–2024"),
])
def test_every(query, text, every, label):
    p = parse(query, TODAY)
    assert p.text == text and p.dates.ranges == [] and p.dates.label == label
    assert [(e["months"], e["years"]) for e in p.dates.every] == every


@pytest.mark.parametrize("query", ["kesäinen ilta", "talvinen maisema", "the falls", "may I", "every oct"])
def test_not_every(query):
    assert not parse(query, TODAY).dates       # how a photo looks, or not a month


def test_every_mask():
    import numpy as np

    from photo_embed.search import date_mask

    taken = np.array(["2021-10-05 10:00:00", "2024-10-31 23:00:00", "2024-11-01 08:00:00", "", "2019-10-02"])
    assert date_mask(taken, [], [{"months": [10], "years": None}]).tolist() == [True, True, False, False, True]
    assert date_mask(taken, [], [{"months": [10], "years": [2020, 2023]}]).tolist() == [True, False, False, False,
                                                                                       False]
    assert date_mask(taken, [("2024-11-01", "2024-12-01")], [{"months": [10], "years": [2024, 2024]}]).tolist() == \
        [False, True, True, False, False]                                  # ranges or every


@pytest.mark.parametrize("y, expected", [(2019, "2019-04-21"), (2023, "2023-04-09"), (2024, "2024-03-31"),
                                         (2025, "2025-04-20"), (2038, "2038-04-25")])
def test_easter(y, expected):
    from photo_embed.dates import easter

    assert easter(y).isoformat() == expected


@pytest.mark.parametrize("query, text, ranges, label", [
    ("Venla and Kaisu at Christmas 2019", "Venla and Kaisu", [("2019-12-24", "2019-12-27")],
     "Christmas 2019 (24–26 Dec 2019)"),
    ("jouluna 2018", "", [("2018-12-24", "2018-12-27")], None),
    ("julafton 2020", "", [("2020-12-24", "2020-12-25")], "Christmas Eve 2020 (24 Dec 2020)"),
    ("last christmas", "", [("2025-12-24", "2025-12-27")], None),       # 2026's is still to come
    ("the christmas before last", "", [("2024-12-24", "2024-12-27")], None),
    ("toissa jouluna", "", [("2024-12-24", "2024-12-27")], None),
    ("juhannus 2021", "", [("2021-06-25", "2021-06-28")], "Midsummer 2021 (25–27 Jun 2021)"),
    ("midsummer 2020", "", [("2020-06-19", "2020-06-22")], None),      # the eve on the 19th
    ("Easter 2023", "", [("2023-04-07", "2023-04-11")], None),
    ("pääsiäisenä 2024 Kauklahdessa", "Kauklahdessa", [("2024-03-29", "2024-04-02")], None),
    ("vappuna 2024", "", [("2024-04-30", "2024-05-02")], None),
    ("laskiainen 2025", "", [("2025-03-01", "2025-03-05")], None),     # Shrove Tuesday 4 March
    ("around new year 2020, fireworks", "fireworks", [("2019-12-31", "2020-01-02")], None),
    ("uudenvuodenaatto 2019", "", [("2019-12-31", "2020-01-02")], None),
    ("itsenäisyyspäivänä 2017", "", [("2017-12-06", "2017-12-07")], None),
    ("Easter 2020-2021", "", [("2020-04-10", "2020-04-14"), ("2021-04-02", "2021-04-06")], "Easter 2020–2021"),
    # before last
    ("Kaisu on a boat the summer before last", "Kaisu on a boat", [("2025-06-01", "2025-09-01")], None),
    ("toissa kesänä", "", [("2025-06-01", "2025-09-01")], None),
    ("year before last", "", [("2024-01-01", "2025-01-01")], None),
    ("i förrfjol", "", [("2024-01-01", "2025-01-01")], None),
])
def test_holidays(query, text, ranges, label):
    p = parse(query, TODAY)
    assert rng(query) == (text, ranges)
    if label:
        assert p.dates.label == label


@pytest.mark.parametrize("query, text", [
    ("christmas dinner, any year", "dinner"),
    ("juhannuksena saunassa", "saunassa"),
    ("joulut", ""),
    ("every Easter", ""),
])
def test_holiday_any_year(query, text):
    p = parse(query, TODAY)
    assert p.text == text and p.dates.label.endswith("any year")
    assert len(p.dates.ranges) == TODAY.year - 1950 + 1


@pytest.mark.parametrize("query, text, label", [
    ("Christmas tree at Mummi's", "Christmas tree at Mummi's", ""),   # a thing, seen for weeks
    ("easter eggs 2020", "easter eggs", "2020"),
    ("jul 2024", "", "Jul 2024"),                                      # July, not Swedish Christmas
    ("joulukuu 2024", "", "Dec 2024"),
    ("juli 2025", "", "Jul 2025"),
])
def test_not_holidays(query, text, label):
    p = parse(query, TODAY)
    assert (p.text, p.dates.label) == (text, label)
