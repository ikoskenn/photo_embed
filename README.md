# photo-embed

Self-hosted semantic search for a family photo library. It runs on one home
computer (a Mac, a Linux host or Windows) and treats the photo folders as
**read-only**:

- **Free-text search** ("start line in strong wind", "birthday cake") with **SigLIP 2**
  image embeddings; Finnish/Swedish queries are translated locally (Opus-MT).
  The query language is detected (the web UI's language menu: Auto, or fixed EN/FI/SV;
  CLI: `--translate auto|en|fi|sv`). One-word queries are translated twice, as typed
  and capitalised, and both are searched ("kännykkä" -> mobile / cell phone).
- **Text in photos** (sail numbers, signs) is OCR'd at index time and matched
  exactly: `FIN 2748` finds the photos where that sail number is readable. A
  number also matches inside a slightly longer one (up to 2 extra digits; 1 for
  3-digit numbers), since OCR often adds digits from the other side of the sail
  or a neighbouring boat: `30587` also finds `030587`. Exact matches come first,
  and the note says how many were partial. A NOT (`-2716`) stays exact.
  **Sailing photos** (a library setting, off by default: the checkbox in the
  status panel, or `photo-embed settings sail-codes on`): a 3-letter country
  code also matches the way OCR reads an optimist sail seen through, with the
  mirrored code in front: `FIN` ~ `MITFIN`, `VIRFIN` (6 letters, ending in the
  code, the same middle letter). Search-time only: no re-indexing.
- **Similar photos** to any photo.
- **Tags and captions**, stored in the index and searchable like OCR text.
- A **web UI** and a **background indexer** that picks up new photos on its own.

Everything runs locally. Models are downloaded from Hugging Face on first use
(SigLIP 2 SO400M ≈ 4.5 GB, Opus-MT ≈ 300 MB each) and cached in `~/.cache/huggingface`.

## Install

**macOS and Linux**, in a terminal:

```sh
curl -LsSf https://raw.githubusercontent.com/ikoskenn/photo_embed/main/install.sh | sh
```

**Windows**, in PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/ikoskenn/photo_embed/main/install.ps1 | iex"
```

The installer gets [uv](https://docs.astral.sh/uv) (which brings its own Python),
installs photo-embed with PyTorch for your hardware (CUDA with an NVIDIA driver,
otherwise the smaller CPU build; Apple silicon uses its GPU), starts it as a
background service at login and opens <http://127.0.0.1:8765>. There, **Add a
folder** to start indexing. Run the same line again to update.

- Face recognition is installed too, but stays off until you turn on "Find faces
  in photos" in the status panel ([Faces](#faces-optional-off-by-default)). To
  leave it out: `PHOTO_EMBED_FACES=0` (`curl … | PHOTO_EMBED_FACES=0 sh`; in
  PowerShell `$env:PHOTO_EMBED_FACES = "0"` first).
- Another port: `PHOTO_EMBED_PORT=8766`. Other settings are listed at the top of
  `install.sh` / `install.ps1`.
- The index lives in `~/Library/Application Support/photo-embed` (macOS),
  `~/.local/share/photo-embed` (Linux) or `%LOCALAPPDATA%\photo-embed` (Windows);
  `$PHOTO_EMBED_HOME` or `--data` chooses another folder.
- On Windows, PyTorch needs a recent Microsoft Visual C++ runtime. If PyTorch
  doesn't load, the installer installs Microsoft's runtime (Windows asks for
  permission once) and checks again.
- On macOS, photos in `~/Pictures` or on external drives may need *Full Disk
  Access* for the service's Python (System Settings → Privacy & Security).

### Uninstall

Stop the service and remove the program (your photos are never touched):

```sh
photo-embed service uninstall
uv tool uninstall photo-embed
```

The index (search data, thumbnails, names of people) stays, so a reinstall
continues where it left off. To delete it too:

```sh
rm -r ~/Library/Application\ Support/photo-embed     # macOS
rm -r ~/.local/share/photo-embed                     # Linux
```
```powershell
Remove-Item -Recurse "$env:LOCALAPPDATA\photo-embed"  # Windows
```

The downloaded models (about 5 GB) are shared caches that other programs may
use as well: `~/.cache/huggingface` (image search and translation; on Windows
`%USERPROFILE%\.cache\huggingface`) and `~/.insightface` (faces). Delete them
to get the space back. uv itself stays as well; to remove it, see
[uv's docs](https://docs.astral.sh/uv/getting-started/installation/#uninstallation).

## From source

```sh
brew install uv          # or: curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --python 3.12

uv run photo-embed roots add /nas/shared/photo      # register photo folders ("library roots")
uv run photo-embed index                            # first indexing run (foreground, with progress)
uv run photo-embed serve                            # web UI: http://127.0.0.1:8765
```

In a checkout, the index is `./data` (once it has one); `uv run pytest` runs the tests.

## Running it 24/7

```sh
uv run photo-embed service install          # starts at login, restarts if it stops
uv run photo-embed service status
uv run photo-embed service uninstall
```

A per-user service, because the GPU, OCR and network mounts belong to the
logged-in session:
- **macOS**: a launchd agent. For a Mac that should come back after a power
  cut, enable automatic login.
- **Linux**: a systemd user unit (`~/.config/systemd/user/photo-embed.service`).
  Install also turns on "linger", so it runs without a login and starts at boot
  (if that is refused: `sudo loginctl enable-linger $USER`).
- **Windows**: a Task Scheduler task run when you log on, restarted on failure
  (less tested than the others). Where the Task Scheduler is refused (some
  managed PCs), a per-user "Run" entry starts it at logon instead; it is then
  not restarted if it stops.

Logs go to `logs/server.log` in the index folder.

By default the server only answers on this computer. To use it from other
devices on the LAN, pass `--host 0.0.0.0 --password …` (to `serve` or
`service install`). A password is then required (HTTP basic auth); on Linux and
Windows the service keeps it in `service.env` in the index folder, readable only by you.
Reinstalling (also by an update) keeps the installed address, password and rescan
interval unless you give new ones; `--host 127.0.0.1` turns access from other devices off.

**On a phone** (same Wi-Fi): open `http://<computer name>.local:8765`; any user name,
the password above. The pages have a phone layout: search with a dense grid, swipe
between photos, the phone's back gesture closes a photo, and the People page opens
on the list of people. "Add to Home Screen" (Safari's share menu, or Chrome's menu)
makes it an app icon that opens full screen. The keyboard's microphone works for
spoken searches. Library folders can be changed only on the computer itself.

**Linux and Windows** differences: OCR uses RapidOCR (PP-OCRv6 on ONNX Runtime,
installed automatically; ~0.4 s a photo on the processor). Compared with Apple
Vision on a family library it found 79% of the same words and 81% of the sail
numbers, plus some text Vision missed; small, distant sail numbers are its weak
spot. `PHOTO_EMBED_OCR=vision|rapidocr|off` overrides the choice. Without an
NVIDIA GPU the image model runs on the processor: searching is quick, but
indexing takes roughly a second a photo. For PyTorch without the large CUDA
libraries on such a machine: `uv pip install --torch-backend=cpu torch`. Finnish word endings use Voikko when
installed (`apt install libvoikko1 voikko-fi`), otherwise built-in rules.

## Library roots

Photos live in one or more **roots** (folders). The index stores paths relative
to the root (Unicode-normalised), so a root can move without re-indexing.

**In the web UI**, *Folders* (header) or *Manage folders…* (status panel) lists
the folders with their state, and lets you add one (path field, a folder browser
with shortcuts to Home, Pictures, `/Volumes/*` and `/nas/*`, or the macOS
folder dialog via *Choose…*), edit it (name, new location, folders to leave out),
pause/resume it, and remove or restore it. New folders are checked first: they
must exist and be readable, and must not overlap a folder already in the library.
For now this works only in a browser **on the computer running photo-embed**
(`http://localhost:PORT`); from other devices the page is read-only.

**Copies.** A picture that is in several folders (identical image data, even if
the metadata differs) is shown once: in search results, the Refine panel's
counts, the timeline and events. The photo view lists its other copies under
*Also in*, and a folder name or tag of any copy still finds it. Which file is
shown: one in a folder *not* marked as a backup, else the first indexed. Mark
folders of backups as **backup** (Edit, or `roots backup NAME on`): their
photos still show when they are nowhere else. The folder list shows how many
photos of each folder are also in another one. Resized or re-saved copies are
different files to photo-embed and still show separately.

**Browsing a folder.** The folder line in the photo view links to all photos in
that folder (not its subfolders), in date order, including those shown from a
copy elsewhere. More load as you scroll, up to 20,000.

**On the command line:**

```sh
photo-embed roots                                   # list, with online/offline/paused/removed status
photo-embed roots add PATH [--name NAME] [--skip FOLDER ...]
photo-embed roots move NAME NEW_PATH                # e.g. SMB mount -> NFS mount
photo-embed roots rename NAME NEW_NAME
photo-embed roots skip NAME Screenshots 2019/private   # folders to leave out (none: clear)
photo-embed roots backup NAME on|off                # a backup: its copies give way (see below)
photo-embed roots pause|resume NAME                 # stop scanning/indexing; photos stay searchable
photo-embed roots remove NAME                       # hide it; index data kept 30 days
photo-embed roots restore NAME
photo-embed roots remove NAME --now --yes           # delete its index data immediately
```

Removing a folder hides its photos at once but keeps the analysis for 30 days,
so restoring is instant; after that the server deletes it. The photo files are
never touched either way.

Safety rules, because roots are often network shares:
- A root that is **missing, unreadable or empty** is marked *offline*, never
  "all deleted". Its photos stay searchable (thumbnails are local). A failed
  check is repeated once after 10 s (an idle share may need a moment: the Mac
  mounts it again and the NAS spins its disks up), and offline roots are checked
  again every 2 minutes. The status panel lists recent online/offline changes with
  the reason.
- A scan that hits an error part-way is abandoned without changing anything.
- Files that a complete scan no longer finds are **hidden** from search
  (`missing`). Removing them from the index is explicit:
  `photo-embed prune [--days N] --yes`.
- Housekeeping folders (`@eaDir`, `#recycle`, `#snapshot`, dot-folders, …) are skipped.
- Photos in folders you add to a root's skip list are hidden like missing files.

## Indexing

`index` scans the roots and processes the job queue in the foreground. The
server does the same in the background: it rescans every 60 min
(`--rescan-interval`), when you click *Rescan now*, and after `photo-embed scan`.
Only one indexer runs at a time (a lock file), so a CLI `index` and the server
never duplicate work.

Each photo is read once. Work is skipped when its result already exists:
- **Identity** is a hash of the *image data* (for JPEG: all segments except
  EXIF/XMP/IPTC/comments), so editing metadata doesn't change a photo's
  identity. Other formats hash the whole file.
- **Duplicates** (same content elsewhere) reuse the existing embedding, OCR
  text and thumbnail, and are shown once (see [Library roots](#library-roots)).
- **Moved or touched files** with unchanged content cost one read and a hash.

`photo-embed stats` shows counts, queued and failed jobs. `photo-embed retry`
re-queues failed ones.

## Faces (optional, off by default)

Installed with the one-line installer: already there; turn on "Find faces in
photos" in the status panel. (An older install without it: run the installer
again.) From source:

```sh
uv sync --extra faces          # installs InsightFace + ONNX Runtime (a plain `uv sync` removes them again)
uv run photo-embed faces on    # or the "Find faces in photos" switch in the status panel (on this computer)
uv run photo-embed faces status
uv run photo-embed faces off               # stop (keeps what was found)
uv run photo-embed faces forget --yes      # delete all face data
uv run photo-embed faces scan              # in the foreground, when the server isn't running
uv run photo-embed faces import OTHER_DATA_DIR [--dry-run]   # names from another index
uv run photo-embed faces export FILE --people "Venla, Kaisu" [--from Anna] [--photos]   # for family
uv run photo-embed faces import FILE.pe-share.zip.age [--same NAME] [--separate NAME] [--trust] [--dry-run]
uv run photo-embed faces shared            # what family members' bundles brought here
uv run photo-embed faces unshare Anna      # take it all away again
```

`faces import` brings the people (names, notes, groups) and face labels from
another index, such as an earlier install or a checkout's `./data`, into this
one. Faces belong to the picture's content, so a photo matches even in another
folder; in a picture both have looked at, each label goes to the face at the
same spot. Labels made here are never overwritten, so it can be run again
after adding folders. `--dry-run` only tells what would change.

**Sharing with family.** The **Sharing** tab of the People page (on the computer
running photo-embed) does all of this with buttons: choose people and make the
file, import a file from a family member, and see or take away what was imported.
Suggestions that come from someone else's file say whose. On the command line,
`faces export` writes what the chosen people look like
to a small file (`.pe-share.zip`): the face vectors of their named faces and
the year of each photo. It holds no photos, file names, times or places. A
family member imports it into their own photo-embed, and from then on their
Suggestions also offer these people for faces that look like them, to confirm
as usual. Nothing is named without them. People are matched by a permanent id
that every person has, so renaming doesn't matter. Someone new to that library is
added without faces of their own. If the name is already someone else's there,
the import waits until told whether they are the same person (`--same NAME`) or
not (`--separate NAME`). A newer file from the same person replaces their earlier one, and
`faces unshare` takes it all away again. Until 3 of someone's faces are named
in a library, matches found only through shared faces stay suggestions and don't
count as "probably them" in searches. Tried on copies of a real library, with names
shared from even years and suggested for photos from odd years: 64–100 % of a
person's faces got the right suggestion (97 % or more for four of six people);
3 of 1,640 got a wrong one of the six names, 7 of 4,144 other people's faces got
one of these names, and no strangers did. The file can recognise these people in any photo:
send it only to family. It is encrypted: `export` makes up a passphrase
(`K7QM-2HXD-9WPA-RT4E`) to tell the recipient another way than the file, by phone or another
app, and `import` asks for it (typed in any case, with or without the dashes).
`--passphrase` asks for your own instead, and `--no-encrypt` leaves the file plain,
for example between your own computers. The file is in the standard
[age](https://age-encryption.org) format. The format is
described in [docs/sharing-format.md](docs/sharing-format.md).

**The same photos in both libraries** (`export --photos`): the file also says
which faces on which photos are, or are not, these people. The recipient's
photo-embed finds its own copies of those photos: the same file by its
content, or a copy made smaller or re-compressed (as messaging apps do) by
the time it was taken, its shape and a small fingerprint of the picture. On
those photos, their names become suggestions, ahead of any look-alike. A "not
Venla" from them keeps Venla from being suggested for that face. With
`import --trust`, their names are given directly to the faces you haven't
named. Your own names always win, and `faces unshare` takes theirs back. This
adds the photos' times, cameras and fingerprints to the file (still no pictures,
places or file names), so it is a separate choice. Tried on copies of a real
library, with 300 photos turned into smaller, re-compressed copies: 296 of them
were found, and 328 of the 332 faces of the people shared got their name
suggested, all of them right (the other 4 were too small to share).

Every photo is looked at once (by content, so copies and moved files are not
redone), after indexing. Each face gets its box, a detection score and an
embedding in the database, and a small crop in `DATA/faces/`. Face data never
leaves this computer, unless you export what someone looks like (above). Model: InsightFace `buffalo_l` (detection + ArcFace),
chosen with `scripts/faces_eval.py` on real photos; downloaded on first use
(~280 MB); **its pretrained models are for non-commercial use only**. About 2–4
photos per second on an M4.

**People page** (`/people`, or the People button): similar unnamed faces are
grouped; name a group at once (deselect the faces that don't belong), or mark
faces as strangers / not faces. Small groups and single faces come many to a
page, with suggested names. Once someone is named, groups and faces that look
like them come with the name filled in; nothing is named without you. The
People tab lists everyone: rename (renaming to an existing name merges the
two), move faces to someone else, or forget a person. Faces smaller than 40 px
are left out unless asked for. Names given in `scripts/faces_eval.py` can be
copied over: `uv run python scripts/faces_eval.py import`.

**Notes and groups**: in a person's view, a *note* ("Venla's sailing buddy") is
shown with the name (under it on the People tab, on hover elsewhere) but not
searched or used in descriptions; *groups* ("purjehdus", "family") are short
labels several people share, and the People tab can be filtered by them.
Names that carry a note in brackets ("Eino K. (purjehdus)") can be split in one
go (*split the names…* on the People tab): a label several people share
becomes a group (a near miss, like a typo, joins it), the rest become notes;
you check the list first. A group works in searches with a capital, like a name
that fits all its people: `Purjehdus`, `Futiksen kanssa`, `Venla ja Purjehdus`
(Venla and someone else from the group), `Venla ilman Purjehdusta`. In lowercase
the word keeps its ordinary meaning (`Venla purjehdus`: Venla sailing, by looks),
since group labels are often ordinary words.

**Suggestions** (a tab on the People page): unnamed faces that look like
someone you named (similarity ≥ 0.45), per person, newest photos first, so new
photos show up there as their faces are found. Deselect the wrong ones (and
the ones you aren't sure of) and confirm: the deselected ones stay unnamed and
may be suggested again later. "…and the rest are not them" also remembers the
deselected ones as "not them": they aren't suggested as that person again.
On **Name faces**, *hide look-alikes of named people* (on unless you turn it
off) leaves those faces out of the groups, so people you haven't named yet come
first instead of more faces of people you have. Every unnamed face is still
offered on one of the two tabs, and Skip only moves to the next group: skipped
groups come round again.

**A person's profile** (click someone in People): about 10 faces spread over
the years they appear in (▶ Play shows them one after another), the people most
often in the same photos, their most frequent activities (marked "more than
others" when clearly more common than for people in general), places, events
and trips, and photos per year; each opens a search. "Include probable matches"
(on unless you turn it off) also counts the unnamed faces recognised as them, as in search;
in the timeline those faces have a dashed frame. The faces shown (the timeline,
and each person's picture on the People page) are chosen for quality: size,
light, sharpness, the face straight on and level (from the eye, nose and mouth
points), and how typical it is of the person at the time (sunglasses, closed
eyes and grimaces count less); a person's picture prefers their recent photos.
Each face is rated once in the background after faces are found ("rating
faces" in the status). Editing the name, note and
groups, and fixing their faces, are behind Edit and Faces.

**In the photo view**, "People in this photo" lists every face (hover one to
see it marked on the photo): a named face can be corrected, a suggested one
confirmed with ✓ (or ✗: not them), and any face named on the spot, also with a
new name, or marked as a stranger or not a face.

**Searching by person**: names given on the People page work in queries, with
Finnish word endings: `Venla`, `Venlan ja Kaisun kanssa` (both in the photo),
`Venla or Kaisu` (either), `Venla purjehtimassa`, `Venla kesällä 2023`,
`veneretki ilman Venlaa` / `not Venla`. Only faces you named count (not
suggestions). A name that is also an ordinary word ("onni", "kirsi") needs a
capital. Results show 👤 who is in each photo; the photo view links to each
person's page.

**Include probable matches** (a checkbox next to the 👤 chip; on unless you turn it off, and the choice is remembered):
also photos with unnamed faces that look very much like someone (similarity
≥ 0.50 to their closest named faces; on the faces named so far that finds 98%
of them, and gave a name to 1 of 400 strangers). These are marked "Venla?" and
counted separately ("incl. 15 probably"). A face you took away from someone is
never "probably" them. Young siblings are the likeliest mix-up: name a few more
of their faces from those years.

## Command-line search

```sh
uv run photo-embed search "dogs playing in snow" --open
uv run photo-embed search "lapset rannalla" --open   # language detected; --translate fi to force
uv run photo-embed similar /nas/shared/photo/some/IMG_1234.jpg --open

uv run photo-embed repl --open          # model stays loaded between queries
search> birthday party
search> fi: syntymäpäiväjuhlat
search> FIN 2748                        # sail number: exact text match
search> sailboat 2748                   # text match, ranked by "sailboat" similarity
search> boats last October             # date filter + "boats"
search> fi: purjeveneet kesällä 2025
search> EM Turkki                       # photos in folders named so come first
search> sunset Hanko                    # place names from GPS (also Hangö, Espoo/Esbo, Thaimaa)
search> boats camera:R5                 # only photos taken with a matching camera or lens
search> girl with no sunglasses         # NOT: hides photos that seem to show sunglasses
search> boats NOT in Espoo              # NOT a place or folder name: leaves those photos out
search> FIN-2716 FIN-583 OR FIN-947     # 2716 and (583 or 947)
search> (boats or ships) sunset         # visual alternatives
search> text: army                      # text match only
search> ocr: /nas/shared/photo/some/IMG_1234.jpg
```

## Notes

- **Model**: default `ViT-SO400M-16-SigLIP2-256` in fp16 on Apple Silicon / CUDA.
  On an M4 it indexes ~12–13 img/s (≈ 2 h per 100k photos). Embeddings are
  stored per model name, so indexes for different models can coexist.
- **Scores** are raw cosine similarities. For text queries they're low
  (~0.05–0.15) and not comparable across queries, so results are ranked, not
  thresholded.
- **New versions**: about once a day the server asks GitHub for the latest
  release of photo-embed. This is a plain request for public information; nothing
  about your photos or library is sent. When a newer version is out, the status
  pill says so, and the status panel links to what's new. To update, run the
  install command again. To turn the check off, use the checkbox in the status
  panel or `photo-embed settings update-check off`.
- **Speed**: most pages answer in tenths of a second. Some results are
  cached and worked out again after changes: probable matches (~0.4 s on
  ~40k faces) and events. After you name faces they are recomputed in the
  background right away. When the server starts, once the model has loaded,
  it gets the first search ready in the background (a few seconds): the
  model's first text query, the translation models already downloaded, the
  photo list, themes, events and probable matches. The status counts are
  cached for a few seconds. Every response has a `Server-Timing` header (browser
  developer tools → Network → Timing) saying what took the time, and API
  requests taking 0.5 s or more are written to the log
  (`slow: GET /api/search 1.20s (translate 0.17s, text model 0.27s, photos 0.70s)`).
- **Formats**: JPEG, PNG, HEIC/HEIF, WebP, TIFF, BMP, GIF. EXIF orientation is
  applied. The capture date comes from EXIF, or else from a date in the file or
  folder name (`IMG_20250602_…`, `2025-06-02 Hanko/`).
- **OCR**: Apple Vision (on-device, ~0.05–0.2 s/photo, on the photo at up to
  4096 px so small, distant sail numbers are still read).
- **Text search rules**: query words containing digits (`2748`, `FIN2748`) and
  `"quoted text"` must all appear in the photo's OCR text, tags or caption.
  Other words only rank the matches (`FIN 2748` puts FIN 2748 above GBR 2748).
  Photos where the code is *visible* (OCR, tags) come before photos that only
  match by folder name. If nothing matches, you get plain visual results and a
  note saying so.
- **Places**: photos with a GPS position get the nearest place name, e.g.
  "Kauklahti (near Espoo), Uusimaa, Finland", shown in the photo view with an
  *Open in map* link. Place, nearby town/city, region and country names are
  searchable in English, Finnish and Swedish (Hanko/Hangö, Turkki, Thaimaa) and
  act like folder names (matching photos first). Lookups run offline against
  [GeoNames](https://www.geonames.org) data (CC BY 4.0), downloaded once
  (~14 MB) into `data/geo/` when the first photo with GPS is found. Photo
  positions never leave the computer.
- **Camera and settings** (camera, lens, focal length, aperture, shutter, ISO)
  are read from EXIF and shown in the photo view. `camera:R5`, `camera:z8`,
  `camera:"EOS 7D"` or a lens (`camera:rf100`) filter the results; click the
  camera name in a photo's details to see all its photos.
  Photos indexed before this existed are read in a quick background pass
  (headers only), or with `photo-embed meta`, which also lists your cameras.
- **Captions in the files**: a caption a photo program stored in the file (XMP
  description from Lightroom, digiKam or Apple Photos; IPTC caption; EXIF
  ImageDescription; Windows' title and comment; EXIF UserComment when it holds
  text) is shown in the photo view as "Caption in the file" and is searchable
  like your own captions. Filler cameras write by themselves ("OLYMPUS DIGITAL
  CAMERA", file names, binary data) is left out. Files are only read.
- **Folder names** are searchable: words that appear in a photo's folder path
  (`EM Turkki`, `Spinnaker`) put those photos first, the rest follow by similarity.
  Place and tag names work the same way. A word typed in lowercase that isn't
  known as a place name doesn't match place names, only folders and tags:
  "boats hanko" (also a pitchfork) doesn't match the town; "boats Hanko" does.
- **Places**: a place name in the query ("veneretki Inkoossa", "boats near Lohja",
  "in Paris") keeps photos taken close by (GPS), within the smallest of 10, 20, 30,
  50, 75, 100, 150, 200 km that finds photos. Each result shows its distance, the
  📍 chip shows the radius (× removes it), and the note says how many photos
  have no location (photos without GPS still match by folder or tag name).
  A photo without GPS but with a camera clock time is placed where the nearest
  photo with GPS within 3 hours was taken (marked "📍 2 km?"; right within 20 km
  99% of the time when tested on a family library). A photo on a trip (days
  away from home, see Events) is placed where the trip's nearest photo with GPS
  was taken, even days apart. This also covers a camera whose clock is hours
  off. Copies of the same picture share a GPS position. If a program added the
  position to one copy only, the others get it too. Dates from file names
  (WhatsApp images) are never used for this: such an image may come from anyone,
  anywhere, and arrive days later (tested: mostly wrong). Photos of unknown
  location are left out unless you tick *include N photos without location*;
  then they rank a little lower, marked "📍 ?" (`unlocated=1` in the API).
  `scripts/geo_eval.py` is the review page used for that test.
  Recognised with Voikko ("Inkoossa" is a place name; "lahdessa" is also "in a
  bay", so it needs a capital: "Lahdessa") and the offline GeoNames list; a word
  Voikko doesn't know counts when capitalised after "in", "near", "at" or alone.
  Names of several words come first ("in Riva del Garda", "Frankfurt am Main",
  "Riva del Gardassa"); generic words alone ("Lake", "Mount") are not places.
  Countries and regions are matched by name as before.
- **Word endings**: inflected words match folder, place and tag names in their
  base form: `veneitä Hangossa` puts photos from Hanko first, `ei Espoossa`
  leaves out Espoo, `majakat` finds a `Majakka` folder. Uses the Finnish analyzer
  Voikko when installed (`brew install libvoikko`; Debian/Ubuntu:
  `apt install libvoikko1 voikko-fi`), with suffix rules for words it doesn't know
  (foreign places like `Cesmessa`); without it, the rules alone (a little less
  accurate). Only words that really occur in your names are matched, and the
  explain view lists them ("espoossa → espoo"). `PHOTO_EMBED_MORPH=voikko|rules|off`
  forces a choice. `scripts/compare_lemmatizers.py` scores analyzers on
  `tests/data/fi_names.tsv`; another analyzer only needs a `lemmas(word)` method
  (`src/photo_embed/morph.py`).
- **Dates** in the query (English, Finnish, Swedish) become a filter on the
  capture date and are removed from the visual search: `last October`,
  `June 2025`, `summer 2025`, `last winter`, `2024`, `2023-2025`, `yesterday`,
  `last 30 days`, `2025-06-01..2025-06-15`, `1.6.2025`, `viime lokakuussa`,
  `kesällä 2025`, `kesäkuu 2025`, `vuonna 2024`, `i somras`, `i fjol`.
  Any year: `every October`, `Octobers`, `joka lokakuu`, `lokakuisin`,
  `lokakuinen` (any form), `kesäisin`, `varje oktober`; a span of years:
  `October 2020-2026`, `kesäisin 2020–2024`. Before last: `the summer before last`,
  `toissa kesänä`, `the year before last`, `i förrfjol`.
  Holidays, by their exact days: Christmas (24–26 Dec; Christmas Eve 24 Dec),
  New Year (31 Dec – 1 Jan), Easter (Good Friday – Easter Monday), Midsummer
  (Midsummer Eve – Sunday), May Day (30 Apr – 1 May), Shrovetide (Saturday –
  Tuesday), Independence Day (6 Dec): `Christmas 2019`, `juhannus 2021`,
  `pääsiäisenä 2023`, `last Christmas`, `toissa jouluna`, `julafton 2020`,
  `pääsiäisinä 2020-2024`. A holiday without a year means every year
  (`christmas dinner`, `juhannuksena saunassa`). `Christmas tree`, `Easter eggs`
  and the like are left to the image search: they are seen on other days too.
  A month or season without a year means the latest one; seasons are
  meteorological (summer = Jun–Aug, winter = Dec–Feb). Photos without a date are
  left out (the note says how many). A 4-digit number after a country code
  (`FRA 2015`) or in quotes is treated as text, not a year. In the web UI, the
  📅 chip shows how the date was understood; × turns date parsing off
  (CLI: `--no-dates`). A query that is only a date lists that period chronologically.
- **NOT**: `no`, `not`, `without`, `except`, `-word` (Finnish `ei`, `ilman`;
  Swedish `inte`, `utan`) negate the next word or "quoted phrase":
  `girl with no sunglasses`, `boats NOT in Espoo`, `FIN2716 -FIN583`,
  `tyttö ilman aurinkolaseja`. A code or quoted text leaves out photos with that
  text; a folder, place or tag name leaves out those photos. Anything else is
  judged from the picture: a photo is hidden when "girl with sunglasses" fits it
  better than plain "girl". That is a guess, so in the web UI the hidden photos
  are listed (collapsed) below the results, and × on the 🚫 chip undoes the NOT.
- **OR** (`or`, `tai`, `eller`) joins the word, "quoted phrase" or (group) on each
  side and binds tighter than the words around it: `FIN-2716 FIN-583 OR FIN-947`
  means 2716 and (583 or 947); `FIN 583 OR FIN 947` works too. Words on both
  sides are visual alternatives: `(boats or ships) sunset`, `koira tai kissa`
  (each photo counts its best match). Dates: `June or August 2025`,
  `kesä 2024 tai 2025`. `no sunglasses or hats` hides both.
- **What matched**: each result shows small hints of why it is there: 🔤 text in
  the photo (with the matched part), 🏷 a tag or caption, 📁 a folder name, 📍 the
  place (and distance), 👁 which alternative fitted best ("mobile" / "cell phone").
  A result with no hints is there because of how the picture looks. The detail
  view repeats them as "Matched: …".
- **How a query is understood**: every query is first turned into a fixed
  structured format (`src/photo_embed/query.py`): what to look for visually, a
  tree of conditions (date, camera, text, name, looks-like, combined with
  all / any / not), boost words and the word forms found for them. The search
  runs only from that format.
  `photo-embed search --explain "..."` prints it, `GET /api/search` returns it as
  `interpretation`, and `POST /api/search {"query": ...}` searches from an edited
  one. New ways to understand queries (e.g. a small local language model) or new
  data (faces) plug in there.
- **Refining results**: under the search, a *Refine* panel shows when the
  results were taken (by year, or by month within two years), who is in them,
  and the towns and folders they're from, with counts. Click to narrow: a year
  or month, people (all of the ones picked), groups (someone from each group
  picked; a person picked too doesn't count for the group), towns or folders
  (any of the ones picked). Picks show as chips above the results and stay in the address, so
  back/forward and links keep them. The counts cover every photo matching the
  search, except for searches only by looks (`sailing boats`), which match every
  photo: then they cover the results shown. API: `GET /api/search?refine=`
  `{"people": [ids], "groups": ["purjehdus"], "period": "2024-07", "places": ["Espoo, Finland"], "folders": ["root/dir"]}`
  (also in `POST /api/search`); the result has `facets`.
- **Events and trips** (*Events* button): photos with a camera time and no gap
  over 4 h form an event (also split where consecutive GPS positions are over
  30 km apart); events away from home (over 50 km from where most photos are
  taken) on two or more days form a trip. Names come from a folder named after
  the event (its photos span a month at most), else the place when away, else
  the date. Photos dated only by their file name (WhatsApp images) are left out.
  On the Events page: rename (✎), hide, join with the card to the
  left or right (“← Join”, “Join →”; any small or hidden events between are joined too);
  click photos to see them on the search page, where the Refine panel works
  within the event (a trip shows its days, and the timeline goes by day). In the
  photo view: the photo's event and trip, and *Start a new event here*. Your
  changes are stored by photo and survive recomputing. Searches list the events
  of their results in the Refine panel. API: `GET /api/events`,
  `PATCH /api/events/{id}` (`title`, `hidden`), `POST /api/events/{id}/join/{other}`,
  `POST /api/events/split` (`image_id`); `refine={"events": ["t123"]}` with an
  empty `q` browses an event.
- **Themes** (what photos seem to show): about 90 activities, occasions,
  scenes and document types ("sailing", "regatta", "birthday", "Christmas",
  "children playing", "screenshot"…), scored from the stored image embeddings
  with SigLIP's calibrated probabilities (a photo gets the themes at 2% or more,
  at most 3). Nothing new is stored or downloaded, and it's instant. Shown in the
  photo view ("Seems to show"), as a *Themes* group in the Refine panel (picks:
  photos with all of them), on event cards, and in a short description of each
  event and trip, written from what is known: dates, places, people, themes and,
  for trips, day by day ("1–2 Apr regatta · 3 Apr lake"). Events that are mostly
  documents or screenshots are hidden on the Events page unless asked for. Needs
  a SigLIP model (the default); themes appear once the model has loaded.
- **Offline models**: once the needed models are cached, nothing contacts
  Hugging Face (`HF_HUB_OFFLINE=1` is set automatically).
- **Storage**: everything in `./data` (`--data` / `$PHOTO_EMBED_HOME`):
  `index.sqlite`, thumbnails (384 px) and previews (2048 px), named by content hash.
  The database is the single source of truth for all metadata.
- **Upgrading from the first prototype** (absolute paths): run once
  `photo-embed migrate --map OLD_FOLDER=NEW_FOLDER ...`. A backup is written
  to `index.sqlite.v1-backup`, and embeddings and OCR carry over.

## Roadmap

1. ✅ CLI prototype: text and similar-image search, OCR
2. ✅ Server: library roots, background indexer, web UI, tags/captions, launchd service
3. ✅ Search: folder names and dates ("EM Turkki", "kesäkuu 2025", "boats last summer").
   ✅ GPS place names, camera filter, places in queries ("near Inkoo", growing radius).
   Still to do: a date picker, years from folder names, a map view, "taken near this photo".
   ✅ NOT (`girl with no sunglasses`, `boats NOT in Espoo`), OR, structured query format.
   ✅ Finnish word endings ("Espoossa" -> Espoo; Voikko + rules). Still to do:
   endings in OCR text (only folder, place and tag names now), maybe a small local
   language model as a fallback interpreter
4. Faces: detection, clustering, naming, approved person tags with regions.
   ✅ Step 0, choosing models on your own photos: `scripts/faces_eval.py`
   (extract a sample → name faces on a local page → report per model, including
   how recognition holds up over the years between photos): InsightFace.
   ✅ Step 1, finding faces in the background (`photo-embed faces on`).
   ✅ Step 2, the People page: grouping, naming, merging.
   ✅ Step 3, suggestions: a Suggestions tab, and naming faces in the photo view.
   ✅ Step 4, search by person (`Venla`, `Venlan ja Kaisun kanssa`, `ilman Venlaa`).
   ✅ "Include probable matches": very likely but unnamed faces, marked "Venla?".
5. Browsing: ✅ refining results (timeline, people, groups, places, folders).
   ✅ Events and trips (found from camera times and GPS; rename, hide, join, split).
   ✅ Themes (activities and scenes from the image embeddings) and event descriptions.
   Tried and set aside: photo captions from a local vision-language model, given
   names, place, time, event and OCR as context (`scripts/caption_eval.py`:
   Qwen3-VL 4B/8B and Gemma 4 E4B through MLX, 3–9 s a photo on an M4). The
   captions were good, but mostly said what the picture and the image search
   already show. Event summaries from the same facts with a small local language
   model (~2 s an event) only reworded the template descriptions and invented
   small details ("we travelled"), so the descriptions stay templates. The context
   builder is kept in `src/photo_embed/captions.py` (needs the `captions` extra, mlx-vlm).
   Next: people often photographed together, places visited often.
6. Sharing with friends. Options, from simplest to most capable:
   - Albums first, needed by every option: pick photos from a search, event or
     trip into a named album. What leaves the computer is resized copies
     (for example 2048 px), without GPS, face names, captions or tags unless
     chosen.
   - Export: an album becomes a folder or zip to share by any means (cloud
     drive, messaging). Nothing new running anywhere; nothing comes back.
   - Static gallery at a secret link: "Publish" builds a small gallery site and
     uploads it to object storage with web serving (for example Cloudflare R2,
     an EU region). Costs cents a month, nothing can reach the home computer,
     and it needn't be on for friends to look. Anyone with the link can see it
     and pass it on; no comments. Unpublishing deletes it.
   - Friends reach the home computer through a tunnel (Cloudflare Tunnel,
     Tailscale Funnel): always up to date, but it exposes the computer that
     holds all the photos and face data. Avoid; a private Tailscale network
     only for close family is the milder version.
   - A sharing hub: a small service of one's own (for example a VPS in Helsinki,
     written in Python like this app) receives albums. Friends can comment and
     maybe name people or add photos, and the home server fetches those back
     on its own schedule (home-initiated only). The only option with
     contributions back, but it means running an internet service: updates,
     backups, abuse protection, maybe logins, other people's data.
   Plan: albums and export first, then the static gallery if links are wanted;
   its albums carry over to the hub if comments turn out to matter. To decide:
   whether other people's children appear in shared photos, link removal and
   expiry (downloaded copies can't be called back), and who owns the account.
   Sharing face names within a family, so the work is done once and suggestions
   learn from everyone's photos: a file format is proposed in
   [docs/sharing-format.md](docs/sharing-format.md).
7. Extras: near-duplicate detection, video keyframes, fuzzy OCR
   matching, Linux OCR backend (RapidOCR)
   Updating from the app: an "Update now" button next to the new-version notice.
   It would run the installer as a separate one-off job (a LaunchAgent, or a
   scheduled task on Windows), because the installer stops the server first. It
   would keep the port, face finding and the PyTorch build, and work only from
   this computer, after a confirmation. The page would wait for the new version
   and point to a log if the update fails. No administrator rights are needed.
   Non-Mac installs: a Docker image (Dockerfile + compose, photos mounted `:ro`,
   CUDA or CPU). Not for the Mac itself: Docker there can't use the GPU (MPS).
8. Later / optional: export hand-made captions, keywords and person regions to
   standard XMP (sidecars or embedded via exiftool) so they outlive this tool.
   Needs write access to the photo folders, so it stays off by default.

## License

MIT (see `LICENSE`). The models it downloads have their own licenses: SigLIP 2
(Apache 2.0), Opus-MT (CC BY 4.0), PP-OCR / RapidOCR (Apache 2.0), GeoNames place
data (CC BY 4.0), and InsightFace's pretrained face models, which are for
**non-commercial use only**.
