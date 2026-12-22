# zotero-cli command reference

Generated from the CLI's own argument parser by
`scripts/gen_skill_reference.py` -- do not edit by hand.

Every command also accepts `--json` (machine-readable envelope on stdout) and
`-v` (diagnostics on stderr). Both are defined on the top-level parser and on
each first-level command, so they may precede the command name or follow it,
but not follow a sub-command: `get --json metadata KEY` parses and
`get metadata --json KEY` does not. Run
`zotero-cli --json-schema` for the output contract.


## `config`

 - `--show-secrets` -- Show full API keys

## `search (alias: s)`

 - `<query>` -- Search query
 - `--mode` -- one of `items`, `tag`, `citekey`, `advanced`, `semantic`, `notes` -- default `items` -- Search mode (default: items)
 - `--qmode` -- one of `titleCreatorYear`, `everything` -- default `titleCreatorYear`
 - `--level` -- one of `articles`, `passages` -- With --mode semantic: search articles or passages (default: passages when chunking is on, articles when off)
 - `--collection` -- Scope to a collection key
 - `--limit` -- default `10`
 - `--conditions` -- JSON conditions for advanced mode
 - `--join-mode` -- one of `all`, `any` -- default `all`
 - `--sort-by`
 - `--sort-direction` -- one of `asc`, `desc` -- default `asc`
 - `--filters` -- JSON filters for semantic mode, e.g. '{"item_type": "book", "tags": "to-read"}'. Changed in 0.18: tags means has-that-tag, several keys in one object are ANDed, and an unknown field is an error. See CHANGELOG.md, 'Upgrading: search filters change in 0.18'.
 - `--all-libraries` -- Search every accessible library at once instead of the active one, labelling each result with its library (items, advanced and semantic modes). Requires the SQLite backend (the default in local mode).
 - `--detail` -- one of `keys_only`, `summary`, `full` -- default `summary` -- How much of each item --json returns (no effect on markdown output)

## `get (alias: g)`

### `get metadata`

 - `<item_key>`
 - `--no-abstract`
 - `--output-format` -- one of `markdown`, `bibtex` -- default `markdown`

### `get fulltext`

 - `<item_key>`

### `get bibtex`

 - `<item_key>`

### `get collections`

 - `--limit` -- default `500`

### `get collection-items`

 - `<collection_key>`
 - `--detail` -- one of `keys_only`, `summary`, `full` -- default `summary`
 - `--limit` -- default `50`
 - `--offset` -- Index of the first item to return, for paging a collection larger than --limit

### `get children`

 - `<item_key>`
 - `--item-keys` -- Comma-separated keys for batch mode

### `get tags`

 - `--limit` -- default `500`

### `get recent`

 - `--limit` -- default `10`
 - `--collection`

### `get libraries`

### `get feeds`

### `get feed-items`

 - `<library_id>`
 - `--limit` -- default `20`

## `annotations (alias: ann)`

### `annotations list`

 - `--item-key`
 - `--pdf-extraction`
 - `--limit` -- default `100`
 - `--format` -- one of `markdown`, `json` -- default `markdown`
 - `--positions` -- Add each stored position to the JSON: page_index, rects (PDF points), rect (x,y,w,h, as update --rect takes)

### `annotations update`

 - `<annotation_key>`
 - `--text`
 - `--comment`
 - `--color` -- Hex, or a Zotero color name: yellow, red, green, blue, purple, magenta, orange, gray
 - `--rect` -- Move or resize an area box: x,y,width,height, normalized 0-1
 - `--page` -- Move an area box to this page
 - `--add-tags` -- Tags to add (comma-separated, or a JSON array if a name has a comma)
 - `--remove-tags` -- Tags to remove (comma-separated, or a JSON array if a name has a comma)

### `annotations delete`

 - `<annotation_key>`

### `annotations create`

 - `--attachment-key` -- **required**
 - `--page` -- **required**
 - `--text` -- Exact text to highlight
 - `--underline` -- Underline --text instead of highlighting it
 - `--rect` -- Area box x,y,width,height, normalized 0-1; `zotero-cli layout` prints boxes for figures and tables; `auto` tightens --near to the figure or panel under it
 - `--near` -- With --rect auto: x,y,width,height hint, kept if the fit moves an edge over 0.03
 - `--note` -- Sticky note centered at x,y, normalized 0-1; its text is --comment
 - `--comment`
 - `--color` -- default `#ffd400` -- Hex, or a Zotero color name: yellow, red, green, blue, purple, magenta, orange, gray
 - `--tags` -- Tags (comma-separated, or a JSON array if a name has a comma)
 - `--open` -- Then show the new annotation in the Zotero reader

### `annotations batch`

 - `--attachment-key` -- **required** -- Attachment for lines that do not name their own
 - `--file` -- default `-` -- JSON Lines (or a JSON array) of {page, text|rect|note, underline, comment, color, tags}, rect may be auto; - reads stdin
 - `--dry-run` -- Locate every highlight and underline and report what it would cover, without writing
 - `--render` -- With --dry-run: draw the plan on page PNGs in DIR
 - `--on-existing` -- one of `skip`, `replace` -- Skip, or replace, entries already there (same page and first 40 characters of comment)

### `annotations preview`

 - `--attachment-key` -- **required**
 - `--pages` -- default `all` -- all (default), 3, 3-6, or 1,4,6-9
 - `--out` -- Folder for the PNGs (default: a new temp folder)
 - `--scale` -- default `1.5` -- Pixels per PDF point

## `layout`

 - `<attachment_key>`
 - `--pages` -- default `all` -- Pages to scan: all (default), 3, 3-6, or 1,4,6-9
 - `--panels` -- Also box each figure panel, from its panel letter (A, B, C ...)

## `notes (alias: n)`

### `notes list`

 - `--item-key`
 - `--limit` -- default `20`
 - `--full`
 - `--raw-html`

### `notes create`

 - `--item-key` -- **required**
 - `--title`
 - `--text` -- Markdown ($math$, tables, zotero:// links, plus <u> <s> <sub> <sup> <mark> <span style="color:red">) or note HTML; - reads stdin
 - `--tags` -- Tags (comma-separated, or a JSON array if a name has a comma)

### `notes update`

 - `--item-key` -- **required**
 - `--text` -- Markdown ($math$, tables, zotero:// links, plus <u> <s> <sub> <sup> <mark> <span style="color:red">) or note HTML; - reads stdin
 - `--append` -- Add the text at the end instead of replacing the note

### `notes delete`

 - `--item-key` -- **required**

## `add`

### `add doi`

 - `<doi>`
 - `--collections` -- Comma-separated collection keys, names, or paths
 - `-c, --collection` -- Collection key, name, or parent/child path (repeatable; not comma-split, so names with commas work)
 - `--tags` -- Tags (comma-separated, or a JSON array if a name has a comma)
 - `--if-exists` -- one of `file`, `skip`, `duplicate` -- default `file` -- When the item already exists: 'file' (default) reuses it and adds missing collections/tags; 'skip' leaves it untouched; 'duplicate' creates a new item anyway
 - `--create-collections` -- Create collections that don't exist yet (including parent/child paths)
 - `--attach-mode` -- one of `auto`, `linked_url`, `import_file`, `none`, `required` -- default auto; none with --attach-file
 - `--attach-file` -- Attach this local PDF instead of fetching one

### `add folder`

 - `<folder>`
 - `-c, --collection` -- Collection (repeatable)
 - `--tags` -- Tags (comma-separated, or a JSON array if a name has a comma)
 - `--if-exists` -- one of `file`, `skip`, `duplicate` -- default `file`
 - `--dry-run` -- Only show each PDF's DOI

### `add url`

 - `<url>`
 - `--collections` -- Comma-separated collection keys, names, or paths
 - `-c, --collection` -- Collection key, name, or parent/child path (repeatable; not comma-split, so names with commas work)
 - `--tags` -- Tags (comma-separated, or a JSON array if a name has a comma)
 - `--if-exists` -- one of `file`, `skip`, `duplicate` -- default `file` -- When the item already exists: 'file' (default) reuses it and adds missing collections/tags; 'skip' leaves it untouched; 'duplicate' creates a new item anyway
 - `--create-collections` -- Create collections that don't exist yet (including parent/child paths)
 - `--attach-mode` -- one of `auto`, `linked_url`, `import_file`, `none`, `required` -- default `auto`

### `add file`

 - `--filepath` -- **required**
 - `--title` -- Override title if metadata extraction misses
 - `--item-type` -- default `document` -- Zotero item type for the new item (default: document)
 - `--collections` -- Comma-separated collection keys, names, or paths
 - `-c, --collection` -- Collection key, name, or parent/child path (repeatable; not comma-split, so names with commas work)
 - `--tags` -- Tags (comma-separated, or a JSON array if a name has a comma)
 - `--if-exists` -- one of `file`, `skip`, `duplicate` -- default `file` -- When the item already exists: 'file' (default) reuses it and adds missing collections/tags; 'skip' leaves it untouched; 'duplicate' creates a new item anyway
 - `--create-collections` -- Create collections that don't exist yet (including parent/child paths)

### `add isbn`

 - `<isbn>`
 - `--collections` -- Comma-separated collection keys, names, or paths
 - `-c, --collection` -- Collection key, name, or parent/child path (repeatable; not comma-split, so names with commas work)
 - `--tags` -- Tags (comma-separated, or a JSON array if a name has a comma)
 - `--if-exists` -- one of `file`, `skip`, `duplicate` -- default `file` -- When the item already exists: 'file' (default) reuses it and adds missing collections/tags; 'skip' leaves it untouched; 'duplicate' creates a new item anyway
 - `--create-collections` -- Create collections that don't exist yet (including parent/child paths)

### `add pmid`

 - `<pmid>` -- One PMID, or several comma-separated
 - `--collections` -- Comma-separated collection keys, names, or paths
 - `-c, --collection` -- Collection key, name, or parent/child path (repeatable; not comma-split, so names with commas work)
 - `--tags` -- Tags (comma-separated, or a JSON array if a name has a comma)
 - `--if-exists` -- one of `file`, `skip`, `duplicate` -- default `file` -- When the item already exists: 'file' (default) reuses it and adds missing collections/tags; 'skip' leaves it untouched; 'duplicate' creates a new item anyway
 - `--create-collections` -- Create collections that don't exist yet (including parent/child paths)
 - `--attach-mode` -- one of `auto`, `linked_url`, `import_file`, `none`, `required` -- default `auto`

### `add bibtex`

 - `--bibtex` -- Inline BibTeX (use - to read from stdin)
 - `--file` -- Path to a .bib/.bibtex file
 - `--collections` -- Comma-separated collection keys, names, or paths
 - `-c, --collection` -- Collection key, name, or parent/child path (repeatable; not comma-split, so names with commas work)
 - `--tags` -- Tags (comma-separated, or a JSON array if a name has a comma)
 - `--if-exists` -- one of `file`, `skip`, `duplicate` -- default `file` -- When the item already exists: 'file' (default) reuses it and adds missing collections/tags; 'skip' leaves it untouched; 'duplicate' creates a new item anyway
 - `--create-collections` -- Create collections that don't exist yet (including parent/child paths)
 - `--attach-mode` -- one of `auto`, `linked_url`, `import_file`, `none`, `required` -- default `auto`

### `add csl-json`

 - `--json` -- Inline CSL JSON (use - to read from stdin)
 - `--file` -- Path to a .json/.csljson file
 - `--collections` -- Comma-separated collection keys, names, or paths
 - `-c, --collection` -- Collection key, name, or parent/child path (repeatable; not comma-split, so names with commas work)
 - `--tags` -- Tags (comma-separated, or a JSON array if a name has a comma)
 - `--if-exists` -- one of `file`, `skip`, `duplicate` -- default `file` -- When the item already exists: 'file' (default) reuses it and adds missing collections/tags; 'skip' leaves it untouched; 'duplicate' creates a new item anyway
 - `--create-collections` -- Create collections that don't exist yet (including parent/child paths)
 - `--attach-mode` -- one of `auto`, `linked_url`, `import_file`, `none`, `required` -- default `auto`

## `collections (alias: coll)`

### `collections create`

 - `<name>`
 - `--parent`

### `collections update`

 - `<collection_key>`
 - `--name` -- New name
 - `--parent` -- Key or name of the new parent collection
 - `--top-level` -- Move out of any parent collection

### `collections search`

 - `<query>`

### `collections manage`

 - `--item-keys` -- **required**
 - `--add-to`
 - `--remove-from`

## `edit`

 - `<item_key>`
 - `--title`
 - `--creators` -- JSON array of creators
 - `--date`
 - `--publication-title`
 - `--abstract`
 - `--tags` -- Replace all tags (comma-separated, or a JSON array if a name has a comma)
 - `--add-tags` -- Tags to add (comma-separated, or a JSON array if a name has a comma)
 - `--remove-tags` -- Tags to remove (comma-separated, or a JSON array if a name has a comma)
 - `--collections` -- Replace the item's collections (comma-separated keys); use `collections manage --add-to` to add without removing
 - `--collection-names` -- Replace the item's collections (comma-separated names)
 - `--doi`
 - `--url`
 - `--extra`
 - `--volume`
 - `--issue`
 - `--pages`
 - `--publisher`
 - `--issn`
 - `--language`
 - `--short-title`
 - `--edition`
 - `--isbn`
 - `--book-title`
 - `--field` -- Set a Zotero metadata field (repeatable; overrides named flags; NAME= clears a field)

## `duplicates`

### `duplicates find`

 - `--method` -- one of `title`, `doi`, `both` -- default `both`
 - `--collection`
 - `--limit` -- default `50`

### `duplicates merge`

 - `--keeper-key` -- **required**
 - `--duplicate-keys` -- **required**
 - `--dry-run`

## `db`

### `db update`

 - `--automatic` -- Run as an automatic update (the server's startup update uses it): passages missing for unchanged items are left for a run without it
 - `--force-rebuild` -- Force complete rebuild of the database
 - `--limit` -- Limit number of items to process (for testing; does not advance the sync watermark)
 - `--fulltext` -- Extract fulltext content from local Zotero database (slower but more comprehensive)
 - `--allow-mass-deletion` -- One-run opt-in when the deletion pass would remove a large share of the library's indexed documents (e.g. after intentionally purging the library)
 - `--config-path` -- Path to semantic search configuration file
 - `--db-path` -- Path to Zotero database file (zotero.sqlite), overrides config
 - `--extraction-workers` -- Parse N attachments in parallel during --fulltext (default: semantic_search.extraction.workers, or 1 for sequential). Capped at the CPU count
 - `--clear-fulltext-cache` -- Discard the transient extracted-fulltext cache before running, forcing every attachment to be re-parsed
 - `--batch` / `--no-batch` -- mutually exclusive
 - `--batch-provider` -- one of `openai`, `gemini` -- Batch provider to use with --batch (default: inferred from the configured embedding model)
 - `--batch-max-tokens` -- Cap estimated tokens enqueued with the provider at once; chunks beyond it are held back; batch-import and --auto-loop submit them as earlier ones finish
 - `--batch-max-requests` -- Cap requests per uploaded batch file
 - `--auto-loop` -- After submitting, keep polling, importing completed batches and submitting held-back chunks until the run finishes
 - `--poll-interval` -- default `60` -- Seconds between --auto-loop polls (default: 60)
 - `--openai-batch` / `--no-openai-batch` -- mutually exclusive
 - `--gemini-batch` / `--no-gemini-batch` -- mutually exclusive

### `db batch-status`

 - `--batch-id` -- Specific batch ID to inspect; can be repeated
 - `--provider` -- one of `openai`, `gemini` -- Which provider's manifests to read (default: inferred from config)
 - `--config-path` -- Path to semantic search configuration file

### `db batch-import`

 - `--batch-id` -- Specific batch ID to import; can be repeated. Importing by id never submits pending chunks; run batch-import without ids to resume a throttled run
 - `--provider` -- one of `openai`, `gemini` -- Which provider's manifests to read (default: inferred from config)
 - `--config-path` -- Path to semantic search configuration file

### `db status`

 - `--config-path`

### `db inspect`

 - `--limit` -- default `20`
 - `--filter-text`
 - `--show-documents`
 - `--stats`
 - `--config-path`

## `library`

 - `<action>` -- one of `switch`, `list`, `reset`
 - `--library-id`
 - `--library-type` -- one of `user`, `group` -- default `group`

## `copy`

 - `--item-keys` -- Comma-separated keys of the items to copy
 - `--source-collection` -- Copy this collection's direct entries instead of --item-keys (not its subcollections); needs --target-collection
 - `--target-collection` -- File the copies in this existing collection of the target library
 - `--target-library-id` -- Library to copy into: 0 or user for the personal library, else a group ID from `zotero-cli library list` (default: the active library)
 - `--target-library-type` -- one of `user`, `group` -- Default: worked out from --target-library-id
 - `--source-library-id` -- Library to copy from, named the same way, or with --source-library-type feed a feed's library ID from `zotero-cli get feeds` (default: the active library)
 - `--source-library-type` -- one of `user`, `group`, `feed` -- Default: worked out from --source-library-id
 - `--if-exists` -- one of `skip`, `file`, `duplicate` -- default `skip` -- When the target already has the item (same DOI, ISBN or URL): 'skip' (default) leaves it untouched; 'file' adds its missing tags and files it in --target-collection; 'duplicate' copies it anyway
 - `--no-notes` -- Leave out child notes
 - `--no-attachments` -- Leave out child attachments
 - `--no-tags` -- Leave out tags

## `outline`

 - `<item_key>`

## `read`

 - `<item_key>`
 - `--start-page` -- First page (required unless --find is given)
 - `--end-page` -- Defaults to --start-page (a single page); with --find, the last page
 - `--find` -- Locate TEXT instead of reading: ranked pages with short snippets (ignores case, punctuation and hyphenation; also folds accents, drops symbols, matches word prefixes, and joins the words of a phrase). Snippets are cleaned, not quotable. --start-page/--end-page narrow the search
 - `--context` -- default `12` -- With --find: words of context on each side of a match (1-60, default 12)
 - `--format` -- one of `text`, `image` -- default `text` -- image writes PNG page images (up to 10 pages) for math, figures and tables
 - `--rect` -- With --format image: crop the start page to x,y,width,height (normalized 0-1), e.g. from `zotero-cli layout`
 - `--grid` -- With --format image: draw a labelled 0.05 grid in page coordinates
 - `--out` -- With --format image: directory for the PNG files (default: a new temporary directory)

## `attach`

 - `<item_key>`
 - `--file` -- Path to a local file to upload (or to link in place, with --link)
 - `--url` -- URL to attach as a link
 - `--filename` -- Override the stored filename
 - `--link` -- With --file: link the file where it is instead of uploading a copy (Zotero's 'Add Link to File'; uses no cloud storage)

## `delete`

### `delete item`

 - `<item_key>`
 - `--allow-note` -- Permit deleting a note (refused otherwise, since a note is usually deleted by mistake)

### `delete collection`

 - `<collection_key>`

### `delete annotation`

 - `<annotation_key>`

## `export`

 - `--item-keys` -- Comma-separated item keys
 - `--collection` -- Export a whole collection instead
 - `--style` -- default `apa` -- CSL style (default: apa)
 - `--format` -- one of `bib`, `citation`, `bibtex` -- default `bib`

## `related`

 - `<identifier>` -- DOI, arXiv ID, or Zotero item key
 - `--direction` -- one of `references`, `citations`, `both` -- default `both`
 - `--limit` -- default `20`

## `coverage`

 - `--collection` -- Scope to one collection
 - `--limit` -- default `200`

## `synthesize`

 - `--collection`
 - `--tag` -- Tags to scope by (comma-separated, or a JSON array if a name has a comma)
 - `--limit` -- default `200`
 - `--format` -- one of `markdown`, `json` -- default `markdown`

## `path`

 - `<item_key>`

## `open`

 - `<item_key>` -- Item or attachment key (not needed with --annotation)
 - `--page` -- 1-based page position, as `read` counts pages
 - `--annotation` -- Annotation key to jump to and select

## `batch`

 - `--item-keys` -- Comma-separated item keys
 - `--query` -- Select items by search query instead
 - `--tag` -- Tags to select by (comma-separated, or a JSON array if a name has a comma)
 - `--add-tags` -- Tags to add (comma-separated, or a JSON array if a name has a comma)
 - `--remove-tags` -- Tags to remove (comma-separated, or a JSON array if a name has a comma)
 - `--set` -- JSON object of Extra keys to set
 - `--remove-keys` -- Comma-separated Extra keys to remove
 - `--limit` -- default `50` -- Most items to select by --query/--tag (at most 1000)
