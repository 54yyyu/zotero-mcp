---
name: zotero-cli
description: Read and write a Zotero library from the shell with the `zotero-cli` command - search papers by keyword or meaning, read PDF full text and page ranges, get and set metadata, manage collections, tags, notes and annotations, add items by DOI/URL/ISBN, and export bibliographies. Use whenever the user asks about their Zotero library, references, citations, papers they have saved, or their reading notes.
---

# Zotero from the shell

When you have shell access, prefer `zotero-cli` for direct library access.

Before using the library, check settings and read access.

```bash
zotero-cli config
zotero-cli --json get recent --limit 1
```

`config` displays settings. `ok: true` from `get recent` confirms read access
even when the library is empty. On failure, report `error.message`. Check
`ZOTERO_DB_PATH` for a custom SQLite location, the running app and enabled
API for local API reads, or `ZOTERO_API_KEY` and `ZOTERO_LIBRARY_ID` for web
reads. SQLite reads can work with Zotero closed. Local API writes require
running Zotero, an enabled local API, and write authorization.

## Always pass --json when you will read the output

Default output is markdown for humans. `--json` gives you one object per
invocation with a stable shape, so you never parse prose:

```json
{"ok": true, "command": "search", "schema": 1, "data": {...}}
{"ok": false, "command": "search", "schema": 1, "error": {"message": "...", "code": "..."}}
```

Both go to **stdout**; `[INFO]`/`[WARN]` diagnostics go to stderr. Check `ok`
before using `data`. Run `zotero-cli --json-schema` for the full contract.

## The core loop

Almost every task is: **find keys → act on keys**. Item keys are 8
characters and are the currency of every command.

```bash
# 1. find - use --detail keys_only to keep the result small while browsing
zotero-cli --json search "attention mechanisms" --limit 10 --detail keys_only

# 2. act - metadata, full text, or a page range
zotero-cli --json get metadata ABCD1234
zotero-cli --json get fulltext ABCD1234
zotero-cli --json read ABCD1234 --start-page 3 --end-page 8
```

Pipe keys straight into the next call:

```bash
zotero-cli --json search "diffusion models" --limit 5 --detail keys_only \
  | jq -r '.data.items[].key' \
  | while read -r key; do zotero-cli --json get metadata "$key"; done
```

## Choosing a search mode

| Mode | Use it for | Command |
|---|---|---|
| `items` (default) | a title, author or phrase you know | `search "Vaswani attention"` |
| `semantic` | a topic or idea, no exact wording | `search --mode semantic "why transformers scale"` |
| `tag` | items you filed under a tag | `search --mode tag "to-read,important"` |
| `advanced` | structured field conditions | `search --mode advanced --conditions '[...]'` |
| `citekey` | a BibTeX citation key | `search --mode citekey smith2020` |
| `notes` | text inside your notes, not item fields | `search --mode notes "research question"` |

Look up a stored identifier in the active library.

```bash
zotero-cli --json search --mode advanced --conditions '[{"field":"DOI","operation":"is","value":"10.1234/refa"}]'
```

For a book, use `ISBN` and its stored value. Keep ISBN hyphens and any stored
DOI URL prefix. On SQLite, keyword search (`--qmode everything`) can match
abstracts or notes and skips these fields. A miss does not rule out an item.

`semantic` needs the search index built (`zotero-cli db status` to check,
`zotero-cli db update` to build). If it is empty, fall back to `items` and
say why rather than reporting no results.

If `zotero-cli db status` shows an "Index migration" section, the index was
built by an earlier version, with its passages in the article-level ChromaDB
collection. Search still works; go ahead. Tell the user once, with the steps it
lists, and that only the update in the last step embeds anything (billed with a
paid embedding API). Ask before running any of it; never migrate on your own.

The same section, or a "Legacy records" note, appears when old records still
store an item's passages under the item's key. They keep working and
`zotero-mcp migrate-index` re-keys them without embedding anything, but treat
it the same way: report it once and ask first. Semantic hits are parent items;
a hit on one of several files shows `Attachment:` in its Location line. Filters
on `title`, `doi`, `tags`, `item_type` and the like read current Zotero data,
and `tags` means "has this tag".

Every search covers one library — the active one. When you don't know which
library holds something, or a search comes up empty and the item might live in
a group library, add `--all-libraries`:

```bash
zotero-cli search "Cladder-Micus" --all-libraries
```

Each result is then labelled `**Library:** <name>`. It needs the SQLite backend,
the default in local mode, and errors clearly if it is not in use, so try it
once and fall back to per-library searches if it is refused. Tag filters work
with it; `--collection` does not, because a collection lives inside one library.

## Reading efficiently

`get fulltext` on a book-length PDF returns a great deal of text. When you
need one section, use the outline to find it and read only those pages. To
locate a passage by its words, `--find` returns the matching pages with short
snippets instead of the pages themselves:

```bash
zotero-cli --json outline ABCD1234
zotero-cli --json read ABCD1234 --find "robustness check"
zotero-cli --json read ABCD1234 --start-page 42 --end-page 55
```

For "what does my library say about X", prefer `search --mode semantic`
followed by targeted `get metadata` over reading whole papers.

## Paging

Listings cap at `--limit`. When more exists, the response says so and names
the next offset:

```bash
zotero-cli --json get collection-items QS7TQPPA --limit 100 --offset 100
```

Keep going until `data.count` is less than `--limit`.

## Writing

Write commands report what they did as text under `data.text`.

```bash
zotero-cli add doi 10.1038/s41586-021-03819-2 -c "Reading List"
zotero-cli edit ABCD1234 --title "Corrected Title" --add-tags reviewed
zotero-cli notes create --item-key ABCD1234 --text "Key finding: ..."
zotero-cli batch --item-keys A1B2C3D4,E5F6G7H8 --add-tags screened
```

Note text is Markdown, converted to Zotero's note format: headings, lists,
tables, code, links (`zotero://` ones stay clickable), `$math$` and `$$display$$`,
plus `<u>`, `<s>`, `<sub>`, `<sup>`, `<mark>` and `<span style="color: red">` or
`background-color` (red, orange, yellow, green, purple, magenta, blue, gray, or
`#hex`). Pipe long text with `--text -`. HTML starting with `<p>`/`<div>` is
kept to the note editor's tags, so a note read with `notes list --raw-html`,
edited and written back with `notes update` keeps its citations and images;
`notes update --append` adds to the end.

`add` is idempotent by default: re-running files the existing item into the
named collection rather than creating a duplicate. Use `--if-exists skip` to
never touch an existing item.

To file a PDF you have: `add doi DOI --attach-file PATH -c COLL --tags T` adds,
files and attaches it in one call. `add folder DIR -c COLL` does that per PDF,
reading the DOI from the metadata and page 1; a missing or ambiguous DOI is
listed, never guessed.

Before a destructive change (`delete`, `duplicates merge`, a `batch` over
many items), confirm with the user and show what will be affected. `delete
item` refuses notes unless `--allow-note` is passed.

## Reading and annotating a paper

```bash
zotero-cli get children ITEM_KEY                          # the PDF's attachment key
zotero-cli read ITEM_KEY --start-page 1 --end-page 99     # end page clamps to the last page
zotero-cli path ATTACHMENT_KEY                            # the PDF file on disk
zotero-cli open ITEM_KEY --page 7                         # show that page in the Zotero reader
zotero-cli open --annotation ANNOTATION_KEY               # jump to one annotation and select it
```

When the user is reading along in Zotero and asks where something is, point
the reader at it with `open` rather than only quoting a page number.
`annotations create --open` does both in one step.

Extracted text is reliable for prose and unreliable for math, figures and
tables: symbols drop out and table cells run together. `read` flags each
page where that happens ("Garbled in this text: Equation (1), Table 2").
For those pages, look at the page itself if you can view images:

```bash
zotero-cli read ITEM_KEY --start-page 4 --format image                         # PNG per page, up to 10
zotero-cli read ITEM_KEY --start-page 4 --format image --rect 0.35,0.49,0.3,0.05   # zoom into one region
zotero-cli read ITEM_KEY --start-page 4 --format image --grid                  # labelled 0.05 grid, to read boxes off
```

To annotate, plan everything, check it, then write it in one run:

1. `zotero-cli --json layout ATTACHMENT_KEY` lists figure, table and
   equation boxes with their captions and a paste-ready `rect_arg`;
   `--panels` adds a box per panel letter (A, B, C ...) when the text has them;
   check `low` ones by eye (an L-shaped panel or ink cut at a neighbour).
2. Write one JSON object per line: `{"page": 4, "text": "exact words",
   "comment": "...", "color": "yellow"}` for a highlight (add
   `"underline": true` to underline instead), or
   `{"page": 3, "rect": "x,y,w,h", "comment": "..."}` for a box, or
   `{"page": 1, "note": "x,y", "comment": "..."}` for a sticky note
   centered on a point (its text is the comment). Copy
   highlight text exactly from `read`; it is searched for on that page and
   two pages either side. A miss lists the nearest `candidates`.
   `"rect": "auto"` with `"near": "x,y,w,h"` tightens the hint to the panel or
   figure under it, moving no edge more than 0.03 and never into another
   entry's box; a snap that would go further keeps your hint (printed as
   `kept hint, snap too large`).
3. `zotero-cli annotations batch --attachment-key ATTACHMENT_KEY --file plan.jsonl --dry-run`
   shows the words each highlight would cover. Fix every miss. `--render DIR`
   also draws the plan as it would be stored; look at the PNGs.
4. Run it again without `--dry-run`. Anything that did not land is listed
   under `data.results` with `ok: false`, and the exit code is 1.

A re-run duplicates unless `--on-existing skip|replace` (matches page plus the
first 40 characters of comment). Check what is stored with `annotations preview
--attachment-key K --out DIR` (PNGs of the real boxes) and `annotations list
--positions` (stored `rect`s). Fix an area box in place, same key:
`annotations update KEY --rect x,y,w,h` (or `--page N`).
Zotero draws an area box's sidebar thumbnail only when something asks for it
(the reader, or `annotations list`). If thumbnails stay missing and the CLI
warns that Zotero failed to render one, restart Zotero; the boxes themselves
are stored correctly.

Colors take Zotero's names: yellow, red, green, blue, purple, magenta,
orange, gray.

Writes in local mode need a one-time `zotero-mcp authorize-local` (Zotero 10
or newer) or web API credentials. A write refused for that reason says so.

## When something looks wrong

- Empty search results: confirm read access as above. For semantic mode,
  check the index with `zotero-cli db status`.
- `ok: false`: read `error.message`. It names the cause.
- A partial-results note on a search means the scan was cut short, not that
  nothing else matched. Narrow the query and re-run.
- An item marked `"deleted": true` is in the trash. Do not treat it as part
  of the live library.

## Full command reference

`reference.md` in this skill directory lists every command and flag. Read it
when you need something not covered above. `zotero-cli <command> --help`
also works for any single command.
