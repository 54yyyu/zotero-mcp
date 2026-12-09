# Docker Images and GHCR Publishing

This project publishes multi-arch Docker images to GitHub Container Registry (GHCR) via `.github/workflows/docker.yml`:

- `ghcr.io/<owner>/zotero-mcp:<tag>-core` - lightweight install (no optional extras)
- `ghcr.io/<owner>/zotero-mcp:<tag>-all` - full install with `[semantic,pdf,scite]`
- Unsuffixed tags (for example `:latest`, `:vX.Y.Z`) point to the `all` flavor

```bash
# Default MCP server mode (stdio)
docker run --rm ghcr.io/<owner>/zotero-mcp:latest

# MCP server mode with explicit transport
docker run --rm ghcr.io/<owner>/zotero-mcp:latest serve --transport streamable-http --host 0.0.0.0 --port 8000

# Standalone CLI mode
docker run --rm -e ZOTERO_APP=cli ghcr.io/<owner>/zotero-mcp:latest search "machine learning"

# Persist config + ChromaDB across runs
docker run --rm -v zotero-mcp-data:/home/app/.config/zotero-mcp --env-file .env ghcr.io/<owner>/zotero-mcp:latest
```

## Flavors

- `core`: base install with no optional extras
- `all`: full install with `[semantic,pdf,scite]`

Flavors are selected at build time through the Docker build arg `INSTALL_EXTRAS`:

- `INSTALL_EXTRAS=""` -> core
- `INSTALL_EXTRAS="all"` -> all

## Tags

The workflow publishes these tags:

- Flavor tags: `*-core`, `*-all`
- Release tags (from `v*` git tags): `vX.Y.Z`, `vX.Y`, `vX` (plus both flavor suffixes)
- Main branch tags: `latest` (plus `latest-core`, `latest-all`)
- Immutable tags: `sha-<shortsha>` (plus flavor suffixes)

Unsuffixed tags map to the `all` flavor.

## Runtime modes

The container entrypoint supports both MCP server and CLI usage.

- Default (`ZOTERO_APP=server`):
  - Runs `zotero-mcp serve --transport stdio` when no arguments are provided
  - Any explicit args are passed to `zotero-mcp`
- CLI mode (`ZOTERO_APP=cli`):
  - Runs `zotero-cli` with provided arguments
  - Defaults to `zotero-cli --help` if no args are passed

## Docker Desktop MCP Toolkit

Docker Desktop 4.62 or later can run this project's published `core` image through an [MCP Toolkit profile](https://docs.docker.com/ai/mcp-catalog-and-toolkit/profiles/). This example uses the [Zotero Web API](configuration.md), so your library must be synced to Zotero. The container's loopback address and filesystem are separate from the desktop Zotero application and its local library.

1. Enable MCP Toolkit in Docker Desktop. Download [`docker/mcp-toolkit.yaml`](../docker/mcp-toolkit.yaml) and save it as `zotero-mcp.yaml` in `~/.docker/mcp/catalogs` (on Windows, `%USERPROFILE%\.docker\mcp\catalogs`). Create the directory if needed.
2. Open a terminal in that directory, then create a profile and add the server definition:

   ```sh
   docker mcp profile create --name zotero
   docker mcp profile server add zotero --server file://zotero-mcp.yaml
   ```

3. In Docker Desktop, open **MCP Toolkit → Profiles → zotero → Zotero MCP**. Set `library_id` to your numeric Zotero user ID or group ID and `library_type` to `user` or `group`, respectively. You can find your user ID and create an API key at [Zotero's security settings](https://www.zotero.org/settings/security#applications). Enter the key as the Toolkit secret `zotero-mcp.api_key`. A key with read access is sufficient for searching and reading items.
4. Connect your client to the `zotero` profile using the [MCP Toolkit client instructions](https://docs.docker.com/ai/mcp-catalog-and-toolkit/get-started/#connect-clients). For manual setup, start the gateway over stdio with `docker mcp gateway run --profile zotero`. In the connected client, list recent Zotero items to verify that the server can read your library.

What this setup cannot do:

- Write tools (adding items, editing notes, tags or collections) need an API key with write access, and for a group library, write access to that group. With a read-only key they fail.
- The `latest-core` image installs no optional extras, so there is no semantic search (`[semantic]`) and none of the PyMuPDF features of `[pdf]` (page layout, page images, outlines, EPUB annotations). Running on the Web API, it does not read Zotero's local SQLite database or attachment files on your disk either.

## Environment variables for containers

Container-specific runtime variables:

- `ZOTERO_APP`: `server` (default) or `cli`
- `ZOTERO_TRANSPORT`: MCP transport used when `ZOTERO_APP=server` and no explicit args are passed (`stdio` default)

Common Zotero MCP variables (same as non-container installs):

- `ZOTERO_LOCAL=true`: use local Zotero API mode
- `ZOTERO_API_KEY`, `ZOTERO_LIBRARY_ID`, `ZOTERO_LIBRARY_TYPE`: web/hybrid access
- `ZOTERO_WEBDAV_URL`, `ZOTERO_WEBDAV_USERNAME`, `ZOTERO_WEBDAV_PASSWORD`: remote attachment download support
- `ZOTERO_EMBEDDING_MODEL`: `default`, `openai`, `gemini`, or supported HF model
- `OPENAI_API_KEY`, `OPENAI_EMBEDDING_MODEL`, `OPENAI_BASE_URL`
- `GEMINI_API_KEY`, `GEMINI_EMBEDDING_MODEL`, `GEMINI_BASE_URL`
- `ZOTERO_DB_PATH`: override path to `zotero.sqlite`

Recommended pattern:

```bash
docker run --rm --env-file .env ghcr.io/<owner>/zotero-mcp:latest
```

## Persistence (config + ChromaDB)

By default, the container stores config and semantic index under:

- `/home/app/.config/zotero-mcp/config.json`
- `/home/app/.config/zotero-mcp/chroma_db/`

To persist configuration and ChromaDB across container restarts, mount that directory:

```bash
docker run --rm \
  -v zotero-mcp-data:/home/app/.config/zotero-mcp \
  --env-file .env \
  ghcr.io/<owner>/zotero-mcp:latest
```

If you run semantic indexing (`zotero-mcp update-db` or `zotero-cli db update`) without this mount, ChromaDB is ephemeral and will be rebuilt in a new container.

## Local build examples

```bash
# Core flavor
docker build -t zotero-mcp:core --build-arg INSTALL_EXTRAS="" .

# Full flavor
docker build -t zotero-mcp:all --build-arg INSTALL_EXTRAS=all .

# Run default MCP server mode
docker run --rm zotero-mcp:all

# Run CLI mode
docker run --rm -e ZOTERO_APP=cli zotero-mcp:all search "transformer models"

# Run with persistent config + ChromaDB
docker run --rm -v zotero-mcp-data:/home/app/.config/zotero-mcp zotero-mcp:all
```
