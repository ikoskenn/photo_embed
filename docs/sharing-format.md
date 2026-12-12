# Sharing face names within a family: a design note

Status: steps 1 and 2 are built (permanent ids; export and import of what people look like).
The rest is a proposal. Roadmap item 6.

Naming faces is the slowest part of setting photo-embed up, and in a family the same
people appear in everyone's photos. This note describes a file format that lets family
members share that work: once one person has named Venla, everyone else's photo-embed
can suggest Venla in their own photos, and photos that several people have get named once.

The same envelope is meant to carry photo-embed's other hand-made data later (tags,
captions, event names, place corrections, albums). Faces come first.

## What there is to share

There are two separate things, and an export can include either or both:

1. **What a person looks like.** The face vectors of their named faces, with the year
   each was taken. This helps people who don't have those photos at all: their
   photo-embed compares its own unnamed faces with them and suggests names. This is
   what makes the face database wider. A grandparent's photos from the 1990s teach a
   grandchild's library what their parents looked like at that age, and the other way round.
2. **Decisions about specific photos.** "This face in this photo is Venla", "...is not
   Venla", "...is a stranger", "...is not a face". These help only someone who has the
   same photo, and they save them the naming.

Part 1 needs no photo identity at all, so it gives away less: no times, cameras or file
hashes, only faces and years.

## The hard parts: identity, not the file layout

### The same photo in two libraries

photo-embed identifies a JPEG by a SHA-256 over its image data, without the metadata
segments (`jpeg1-…` in `hashing.py`). So a file copied from one person's phone into
another's library matches exactly, even after either of them edits its tags.

A copy that went through a messaging app or was resized does not match. For those,
each photo also carries fallback keys:

| Key | What it is |
|---|---|
| `taken` | Capture time from EXIF, local time as written by the camera |
| `camera` | Camera make and model |
| `aspect` | Width / height after EXIF rotation, 3 decimals |
| `dhash` | A 64-bit perceptual hash: EXIF-rotate, grayscale, resize to 9×8 (box filter), one bit per pixel for "brighter than the pixel to its right", row by row; 16 hex digits |

Two photos count as the same if the exact hash matches. Otherwise they count as the same
when **all** of these hold: the dHashes differ in at most 4 bits, the capture times are
within 2 seconds (the same day if either has only a date), and the aspect ratios are
within 1 %. Of the photos that pass, the ones taken closest in time get the decision. A
copy keeps the time and a burst shot doesn't, so this is usually one photo; several when
a library holds versions of one photo. The dHash is computed from photo-embed's own
thumbnail (384 px, upright).

How the thresholds were chosen, on the user's photos:
- 200 photos, each shrunk and re-compressed twice (1600 px at quality 60, 1280 px at 50):
  every copy's dHash was within 4 bits of the original's, and the aspect ratio within 0.5 %.
- Different photos taken on the same day: 1.2 % of pairs came within 4 bits. Most were
  burst shots and other versions of the same photo. Matching the time first, and then
  the face box, takes care of most of the rest.

Face boxes are stored as fractions (0..1) of the EXIF-rotated image, as photo-embed
already does. They survive resizing, but not cropping. An imported box is applied to a
local face if they overlap by at least half (intersection over union ≥ 0.5).

### The same person in two libraries

Names don't work as identifiers. "Anna" in two families may be two people, and one
grandmother is "Mummi" to the grandchildren and has her own name to her friends. So:

- Every person gets a **permanent random ID** (a UUID) when first named. It never
  changes, also not when the person is renamed or merged.
- Names are **labels** given by an annotator. Two family members can use different
  labels for the same ID.
- When two people turn out to have named the same person separately, a `same_person`
  record links the two IDs. Both stay valid.

### Who said what

Every record says who made it (an annotator ID, listed with a display name in the
manifest), when (UTC), and for names how: by hand, an accepted suggestion, or a whole
group named at once. That lets an importer decide how far to trust each source, and
lets "Kaisu said this is *not* Venla" win over an older automatic match.

photo-embed already keeps some of this: tags and captions have `origin` and `author`,
and `face_rejects` holds "not this person". Since schema version 11 every person has a
permanent id (`people.uid`, `p-<uuid>`). When two people are merged, the id of the one
that disappears keeps working: it is kept in `person_aliases` and leads to the one that
remains. Each installation has an annotator id (`a-<uuid>`, in `meta`).

## The bundle

One zip file, `NAME.pe-share.zip`, UTF-8 throughout, encrypted for sending as
`NAME.pe-share.zip.age` (see Privacy):

| File | Contents |
|---|---|
| `manifest.json` | Format version, created by and when, models, annotators, which people and parts are included |
| `people.jsonl` | People: IDs, labels, links between IDs, withdrawals |
| `faces.jsonl` | Faces and the decisions about them |
| `vectors.npy` | Face vectors: float16, shape (faces, 512), L2-normalised; row `n` belongs to the face with `"vector": n` |
| `crops/` | Optional: small face pictures (JPEG, ~160 px), named in the face records |

JSON Lines keeps the data readable, easy to diff and easy to merge. Records are only
ever added: a correction is a new record that wins because it is newer. That makes the
same format work for syncing as well as one-off files ("everything since last time").
An importer ignores record types it doesn't know, so later versions can add types
without breaking older readers.

### manifest.json

```json
{
  "format": "photo-embed-share/1",
  "created_at": "2026-12-12T18:30:00Z",
  "created_by": "a-5b1e…",
  "annotators": {"a-5b1e…": "Anna", "a-90c2…": "Bert"},
  "face_model": "insightface/buffalo_l",
  "parts": ["looks", "decisions", "crops"],
  "people": ["p-3f7a…", "p-c41d…"]
}
```

### people.jsonl

```json
{"type": "person", "person": "p-3f7a…", "label": "Venla", "by": "a-5b1e…", "at": "2026-11-02T09:14:00Z"}
{"type": "person", "person": "p-c41d…", "label": "Mummi", "by": "a-5b1e…", "at": "2026-11-02T09:20:00Z"}
{"type": "same_person", "person": "p-c41d…", "as": "p-77e0…", "by": "a-90c2…", "at": "2026-12-01T17:00:00Z"}
{"type": "withdrawn", "person": "p-c41d…", "by": "a-5b1e…", "at": "2026-12-10T08:00:00Z"}
```

### faces.jsonl

A face (what was detected) and decisions about it are separate records, so a face can
be shared once and decided on by several people.

```json
{"type": "face", "face": "f-8d2c…", "vector": 0, "year": 2019, "crop": "crops/0.jpg",
 "photo": {"hash": "jpeg1-4be1…", "taken": "2019-07-14T12:03:55", "camera": "Google Pixel 3",
           "aspect": 1.333, "dhash": "9f3c0e71a4d2b860"},
 "box": [0.412, 0.188, 0.091, 0.121], "by": "a-5b1e…", "at": "2026-11-02T09:14:00Z"}
{"type": "named", "face": "f-8d2c…", "person": "p-3f7a…", "how": "by_hand", "by": "a-5b1e…", "at": "2026-11-02T09:14:00Z"}
{"type": "not", "face": "f-8d2c…", "person": "p-c41d…", "by": "a-90c2…", "at": "2026-12-01T17:02:00Z"}
{"type": "stranger", "face": "f-1a90…", "by": "a-5b1e…", "at": "2026-11-03T10:00:00Z"}
{"type": "not_a_face", "face": "f-66b3…", "by": "a-5b1e…", "at": "2026-11-03T10:01:00Z"}
```

`how` is `by_hand`, `accepted_suggestion` or `named_group`. In a "looks only" export
the face records have no `photo` or `box`, and only `named` decisions are included.

Size: 1,500 faces take about 1.5 MB of vectors, plus about 10 KB per face picture.

### Why also face pictures

The vectors only mean something to the model that made them. If photo-embed ever
changes its face model, shared vectors become useless, but shared face pictures can be
run through the new model. They also let the person importing check suggestions by eye.
They are the most sensitive part, though, so including them is a separate choice when
exporting, off by default.

## Importing

- Imported data is kept apart from one's own, tagged with its source, so a whole import
  can be removed again ("forget what Bert shared").
- **One's own decisions always win** over imported ones. Among imported ones, the newest
  wins, but an older `not` is never overridden by an automatic match.
- Imported names arrive as **suggestions to confirm**, not as settled names, until the
  user marks a source as trusted.
- Imported vectors join the comparison that suggests names (`people.py`: the mean
  similarity to a person's 3 closest named faces), so a person named only in someone
  else's library can still be suggested.
- A `withdrawn` person's imported data is deleted on the next import from that source.
- A bundle whose `face_model` differs from the local one: vectors are skipped. Crops,
  if included, are re-encoded with the local model.

## Privacy

Even within a family:

- **Export by person, never "everything".** A face vector can recognise that person in
  any photo, anywhere: it is biometric data. Unnamed faces and strangers are never
  exported. The exporting person chooses who is included, and should ask the adults.
- **Withdrawal.** Anyone can ask to be taken out. A `withdrawn` record tells importers
  to delete what they got. It can't recall copies already made, but the tools should
  honour it.
- **Encrypt for the journey.** A bundle sent by email or a cloud drive is encrypted with
  [age](https://age-encryption.org): `NAME.pe-share.zip.age`. photo-embed encrypts and
  decrypts it itself, so nobody has to handle the tool. Built: a passphrase (age's scrypt
  mode). By default it is made up: 4 groups of 4 characters without look-alikes, about 79
  bits, told to the recipient another way than the file. Later, for families who exchange
  often: the family members' age keys, so no passphrase needs passing on.
- **Least by default.** The default export is "looks" for the chosen people, with no
  photo keys and no face pictures. Decisions about photos and face pictures are
  extra choices.

## Other formats

**XMP face regions (MWG Regions)** are the standard way to store named face boxes in a
photo's metadata, read by Lightroom, digiKam and others. They hold names and boxes but
no person IDs, vectors or provenance, so they can't replace the bundle. They are a
separate, later export for other apps (roadmap item 8). That needs sidecar files or
write access to the photo folders, so it stays off by default.

## Steps

1. ✅ Permanent person IDs (a UUID column for `people`) and an annotator ID per
   installation. Small, and everything else depends on it. `photo-embed faces import`
   (from another index) carries the ids over: a person new here keeps theirs, and one
   already here gets theirs as a second id.
2. ✅ Export and import of "looks", with imported vectors feeding suggestions. The most
   benefit for the least matching work. Built as `photo-embed faces export / import /
   shared / unshare` (`sharing.py`). As built:
   - A person in a bundle is matched by id. A person new to the library is added. One
     whose name is someone else's here waits for `--same` / `--separate`; the faces wait too.
   - Imported faces are stored per source (`share_sources`, `shared_people`,
     `shared_faces`) and are only used for suggestions. A person's matches count as
     "probably them" in searches once 3 of their faces are named in this library.
   - A newer bundle from the same annotator replaces the earlier one. `unshare` removes
     a source, the people it added (while they have no faces named here), and the
     second ids it gave.
   - Faces smaller than 40 px are not exported. `named` records carry no `how` yet.
   - Encrypted by default with a made-up passphrase (see Privacy).
   - The People page has a Sharing tab (on the computer running photo-embed
     only): export, import with the same/separate questions, the list of
     imports with Unshare. Suggestions from shared data say whose they are.
   - Not yet: face pictures.
3. ✅ Decisions about photos, with exact and fallback photo matching. Built as
   `faces export --photos` and `faces import [--trust]`. As built:
   - Exported: `named` and `not` decisions for the chosen people, with the photo keys
     and the face box. Strangers and "not a face" are not exported (they are about
     other people).
   - On import, each photo is matched (`match_photos`) and kept in `shared_decisions`.
     Faces are matched by box overlap when suggestions are worked out, so photos whose
     faces are found later still get them.
   - A family member's name is suggested for that face (ahead of any look-alike), but
     not used in searches. Their `not` works like one's own.
   - `--trust` names the faces directly, but only faces with no name and no "not them"
     here. The names given are kept in `shared_applied`, so `unshare` takes back those
     still as they were left.
   - Tried on two copies of the user's library, with 300 photos turned into smaller,
     re-compressed copies: 296 found, 328 of 332 faces got the right suggestion, none
     a wrong one. The other 4 were smaller than the 40 px export limit.
4. The other kinds of data (tags, captions, events, albums) as new record types.
5. Syncing through the sharing hub instead of files: "send everything since last time".

## Open questions

- Shared children's faces: who decides, and should the format record who agreed?
- Should a source be trusted per person ("Bert's names for his own family") rather
  than as a whole?
- How to show the source in the interface: "Venla (from Bert)"?
- Should an importer that removes a shared name tell the sender? That needs a way back,
  which the file exchange doesn't have, only syncing would.
