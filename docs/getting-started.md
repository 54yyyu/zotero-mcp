# Getting Started with Zotero MCP

This guide walks you through installing Zotero MCP and connecting it to your AI assistant. For every setting, see [Configuration](configuration.md); for problems, see [Troubleshooting](troubleshooting.md).

**Requirements**
- Python 3.10+
- Zotero 7+ (for local API with full-text access)
- An MCP-compatible client (e.g., Claude Desktop, ChatGPT Developer Mode, Cherry Studio, Chorus)

## Installation

```bash
uv tool install zotero-mcp-server   # recommended
pip install zotero-mcp-server       # or with pip
pipx install zotero-mcp-server      # or with pipx
nix profile install github:54yyyu/zotero-mcp   # or with Nix (core install, no extras)
```

Optional extras (`semantic`, `pdf`, `scite`, `all`) are listed in the [README](../README.md#optional-extras). If you are new to the command line, the community-built [Zotero MCP Setup](https://github.com/ehawkin/zotero-mcp-setup) has a macOS GUI installer (DMG), one-click install scripts for Mac and Windows, and a step-by-step guide.

## Configure Zotero

The server needs to know how to connect to your Zotero library. There are two main ways to do this.

### Option 1: Local Zotero (Recommended)

If you're running Zotero 7 or later on the same machine, you can connect to the local API:

1. Allow local connections in Zotero's settings:
   - Open Zotero
   - Open Settings (Edit → Settings on Windows/Linux, Zotero → Settings on macOS) → Advanced → Miscellaneous
   - Tick "Allow other applications on this computer to communicate with Zotero"

   ![Zotero local API](zotero-local-api.png)

2. Set the environment variable:
   ```bash
   export ZOTERO_LOCAL=true
   ```

For **writes** you have two routes. On Zotero 10 or newer, run `zotero-mcp authorize-local` once and writes go straight to the running Zotero — see [Local write support](configuration.md#local-write-support). On any older Zotero the local API is read-only, so also set the web API variables below and the server writes through the Zotero web API instead ("hybrid mode": fast local reads, web API writes).

### Option 2: Zotero Web API

If you want to connect to your Zotero library via the web API:

1. Get your Zotero API key:
   - Go to [https://www.zotero.org/settings/keys](https://www.zotero.org/settings/keys)
   - Create a new key with appropriate permissions (at least "Read" access)

2. Find your library ID:
   - For personal libraries, your user ID is available at the same page
   - For group libraries, it's the number in the URL when viewing the group

3. Set the environment variables:
   ```bash
   export ZOTERO_API_KEY=your_api_key
   export ZOTERO_LIBRARY_ID=your_library_id
   export ZOTERO_LIBRARY_TYPE=user  # or 'group' for group libraries
   ```

   For a self-hosted server that speaks the Zotero Web API (such as
   [altero](https://github.com/eseifert/altero)), also set `ZOTERO_API_URL` to its
   base URL, the same value as Zotero desktop's `extensions.zotero.api.url`.

## Integrating with Claude Desktop and Claude Code

1. **Auto-configure** (recommended):
   ```bash
   zotero-mcp setup
   ```

   `zotero-mcp setup` probes every known location of `claude_desktop_config.json`, writes to each one it finds, and prints the absolute path(s) it wrote so you can confirm it matched the build you actually run.

2. **Manual configuration**: for Claude Desktop, open its configuration file:
   - On macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
   - On Windows: `%APPDATA%\Claude\claude_desktop_config.json`

   Some Claude Desktop builds store the file elsewhere, for example
   `%LOCALAPPDATA%\Claude-3p\claude_desktop_config.json` on Windows or
   `~/Library/Application Support/Claude-3p/claude_desktop_config.json` on macOS.

   For Claude Code, add the server to `~/.claude.json`. The entry is the same for both:
   ```json
   {
     "mcpServers": {
       "zotero": {
         "command": "zotero-mcp",
         "env": {
           "ZOTERO_LOCAL": "true",
           "ZOTERO_API_KEY": "YOUR_API_KEY",
           "ZOTERO_LIBRARY_ID": "YOUR_LIBRARY_ID"
         }
       }
     }
   }
   ```

   For **local reads**, `ZOTERO_LOCAL: "true"` is all you need — drop the `ZOTERO_API_KEY` and `ZOTERO_LIBRARY_ID` lines entirely. Keep them only for web API writes on a Zotero older than 10 (for a group library, also set `ZOTERO_LIBRARY_TYPE: "group"`).

   > **Important Note**: Environment variables set in the shell you run `claude` in will override these values.

   > **Tip:** If Claude Desktop reports it can't find the `zotero-mcp` command, use the
   > absolute path instead (run `zotero-mcp setup-info` or `which zotero-mcp` to find it) —
   > GUI apps don't always inherit your shell `PATH`.

3. **Use it**:
   1. Start Zotero desktop (make sure the local API is enabled)
   2. Launch Claude Desktop / Claude Code
   3. In Claude Desktop, the Zotero tools appear in the tools interface (if not, check the connections menu under Settings). In Claude Code, run `/mcp` and make sure the Zotero server is connected.

If your agent has a shell (Claude Code, Cursor, Codex …), you can use `zotero-cli` through an agent skill instead of the MCP server: `zotero-mcp install-skill`. It puts 98 tokens in context until it is used; once it fires and the agent reads its full reference, it costs about the same as the MCP tools. See [CLI and agent skill](cli.md).

## Integrating with Tencent WorkBuddy

Install Zotero MCP and complete [local Zotero setup](#option-1-local-zotero-recommended)
on the same computer as WorkBuddy. Keep Zotero open. WorkBuddy starts the MCP
server as a local process, and local reads need no Zotero Web API key.

In WorkBuddy, open **专家 · 技能 · 连接器 → 连接器** (Connectors). Choose
**自定义连接器 → 添加 MCP** (Custom Connectors → Add MCP). Merge this entry into
`mcpServers` in the `mcp.json` editor, keeping any existing entries. See [Tencent's WorkBuddy setup steps](https://docs.ardot.tencent.com/ardot-mcp/ide-integration.html#workbuddy) and the [WorkBuddy MCP configuration reference](https://open.workbuddy.cn/docs/connector).

```json
{
  "mcpServers": {
    "zotero": {
      "type": "stdio",
      "command": "zotero-mcp",
      "args": ["serve"],
      "env": { "ZOTERO_LOCAL": "true" }
    }
  }
}
```

Save the configuration and enable `zotero` in the MCP service manager. If
WorkBuddy cannot find the executable, use `zotero-mcp setup-info` to find its
full path and put that path in `command`. Windows JSON paths can use forward
slashes, as in `C:/full/path/to/zotero-mcp.exe`.

In a WorkBuddy chat, ask it to call `zotero_get_collections`. Check the tool
result to confirm it can read your Zotero library.

## Integrating with VS Code and GitHub Copilot

Install Zotero MCP and complete [local Zotero setup](#option-1-local-zotero-recommended)
above, then open a local project folder in VS Code with GitHub Copilot enabled.
These examples use local reads, so no Zotero API key is needed.

### Copilot personal configuration

In current VS Code, run **MCP: Add Server** from the Command Palette, choose
**Command (stdio)**, enter `zotero-mcp serve --transport stdio`, and name the
server `zotero`. Choose **Global > Copilot Global** for a personal configuration.
Run **Chat: Open Customizations**, select **MCP Servers**, and edit the entry to
set `ZOTERO_LOCAL` in its environment. The resulting entry in
`$COPILOT_HOME/mcp-config.json` (or `~/.copilot/mcp-config.json` when unset) is:

```json
{
  "mcpServers": {
    "zotero": {
      "command": "zotero-mcp",
      "args": ["serve", "--transport", "stdio"],
      "env": {
        "ZOTERO_LOCAL": "true"
      }
    }
  }
}
```

Merge the entry into an existing file rather than replacing other servers.
On Windows, the default personal file is
`%USERPROFILE%\.copilot\mcp-config.json`.

### VS Code workspace configuration

For a VS Code workspace/Local harness configuration, create `.vscode/mcp.json`
in the project folder and merge this entry. This format uses `servers`:

```json
{
  "servers": {
    "zotero": {
      "type": "stdio",
      "command": "zotero-mcp",
      "args": ["serve", "--transport", "stdio"],
      "env": {
        "ZOTERO_LOCAL": "true"
      }
    }
  }
}
```

Newer VS Code versions label these VS Code-specific destinations deprecated in
the guided setup, while retaining compatibility. Eligible entries are also
forwarded to Copilot sessions; entries requiring interactive input variables
are not. See VS Code's [configuration formats](https://code.visualstudio.com/docs/agents/reference/mcp-configuration)
and [configuration destinations](https://code.visualstudio.com/docs/agent-customization/mcp-servers#choose-a-configuration-destination)
when choosing a scope. `zotero-mcp setup` configures Claude clients; it is not
required for either VS Code configuration.

### Start and verify

Run **MCP: List Servers**, select `zotero`, and choose **Start Server** (or restart
it after a configuration change). Review any trust prompt, then use the same
agent harness for which you configured the server. Ask it to
"Use `zotero_get_collections` to list the collections in my Zotero library."
Inspect the tool call and result to confirm that the server can read your
library, rather than relying only on the chat's answer.

If startup fails, select the server's **Show Output** action. A command-not-found
error usually means VS Code did not inherit the installation's `PATH`. Find the
executable with `zotero-mcp setup-info`, `Get-Command zotero-mcp` (PowerShell), or
`command -v zotero-mcp` (macOS/Linux). Put its full path in `command`, keeping
`args` separate; Windows JSON paths can use forward slashes, for example
`"command": "C:/full/path/to/zotero-mcp.exe"`.

With WSL, SSH or Dev Containers, check where the server command runs: its
`localhost` and Zotero database paths belong to that environment. The examples
above assume the server can access the desktop Zotero installation locally.
See [VS Code's server troubleshooting](https://code.visualstudio.com/docs/agents/run/manage-mcp-servers#troubleshoot-mcp-servers)
and this project's [Troubleshooting](troubleshooting.md) for more diagnostics.

## Integrating with the ChatGPT desktop app and Codex

For local reads in the ChatGPT desktop app or Codex CLI, use a local `stdio`
server. Install Zotero MCP, enable the [Zotero local API](#option-1-local-zotero-recommended),
and keep Zotero open. The client launches `zotero-mcp` on your computer, so this
connection needs neither a tunnel nor a Zotero Web API key.

In the desktop app, go to **Settings → MCP servers → Add server**. Name the
server `zotero`, choose **STDIO**, and enter the command `zotero-mcp` with the
argument `serve`. Set `ZOTERO_LOCAL` to `true` in the server's environment,
then save and restart the app. See [OpenAI's MCP setup guide](https://learn.chatgpt.com/docs/extend/mcp?surface=desktop).

You can also add the equivalent entry to `~/.codex/config.toml` (on Windows,
`%USERPROFILE%\.codex\config.toml`). The desktop app and Codex CLI share this
file. Use one setup method, and keep any other MCP server entries in the file.

```toml
[mcp_servers.zotero]
command = "zotero-mcp"
args = ["serve"]
env = { ZOTERO_LOCAL = "true" }
```

If the desktop app cannot find the command, run `zotero-mcp setup-info` to find
the installed executable and use its absolute path for `command`. In TOML on
Windows, you can use forward slashes in the path.

In a local session, use `/mcp` to check that `zotero` is connected. Then ask
the assistant to call `zotero_get_collections` and check the result to verify
it can read your library. The server connection stays on your computer, but
tool results used in the conversation can be sent to the model provider.

For a hosted ChatGPT session, see [the Secure MCP Tunnel instructions below](#integrating-with-openais-chatgpt).

## Authenticated HTTP clients

For clients that connect over HTTP, set `ZOTERO_MCP_AUTH_TOKEN` on the server and
start it on loopback:

```bash
zotero-mcp serve --transport streamable-http --host 127.0.0.1 --port 8000
```

See [HTTP authentication and network access](configuration.md#http-authentication-and-network-access)
for token generation, persistent configuration, and non-loopback bind rules.
The examples below expect the same token in each client's environment. Starting
a client in another terminal does not automatically copy the server's environment.
For a remote deployment, replace the loopback URL with your authenticated HTTPS
endpoint.

### Claude Code

Merge this entry into your project's `.mcp.json`. Claude Code expands the token
from its environment when reading the HTTP headers:

```json
{
  "mcpServers": {
    "zotero": {
      "type": "http",
      "url": "http://127.0.0.1:8000/mcp",
      "headers": {
        "Authorization": "Bearer ${ZOTERO_MCP_AUTH_TOKEN}"
      }
    }
  }
}
```

Start Claude Code with that environment variable set, then check `/mcp`.
See [Claude Code's MCP configuration](https://code.claude.com/docs/en/mcp#environment-variable-expansion-in-mcp-json).
The earlier Claude Desktop example uses local `stdio` and needs no HTTP token.

### Codex

Add this entry to `~/.codex/config.toml`:

```toml
[mcp_servers.zotero]
url = "http://127.0.0.1:8000/mcp"
bearer_token_env_var = "ZOTERO_MCP_AUTH_TOKEN"
```

The value is the environment variable's name; Codex reads its contents and sends
the bearer header. Set it in the environment that launches Codex.

### Cursor

Merge this entry into `~/.cursor/mcp.json` or your project's `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "zotero": {
      "url": "http://127.0.0.1:8000/mcp",
      "headers": {
        "Authorization": "Bearer ${env:ZOTERO_MCP_AUTH_TOKEN}"
      }
    }
  }
}
```

Ensure Cursor inherits the variable, then restart it. Cursor uses the
`${env:NAME}` syntax for [configuration interpolation](https://cursor.com/docs/mcp#config-interpolation).

## Integrating with OpenAI's ChatGPT

For the ChatGPT desktop app running locally, see [the local stdio setup](#integrating-with-the-chatgpt-desktop-app-and-codex).
The instructions here are for a hosted ChatGPT connection.

Hosted ChatGPT connects to an MCP server with OAuth or with no authentication; OpenAI's
[authentication docs](https://developers.openai.com/plugins/build/auth#client-identification)
say it cannot present custom API keys, so it cannot send `ZOTERO_MCP_AUTH_TOKEN`.
Do not work around that by exposing an unauthenticated server through a public
tunnel: anyone with the URL could use every tool, writes included.

The supported route is OpenAI's [Secure MCP Tunnel](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels),
which runs zotero-mcp as a local `stdio` process and opens only an outbound
connection to OpenAI, so there is no public listener to protect. It needs
ChatGPT developer mode and a tunnel in your OpenAI Platform organization
(Tunnels permission Read + Manage to create it, Read + Use to run it).

1. Install [tunnel-client](https://github.com/openai/tunnel-client)
   (`brew install openai/tools/tunnel-client` on macOS; see its README for other platforms).
2. Create a tunnel in [Platform tunnel settings](https://platform.openai.com/settings/organization/tunnels)
   and export its runtime key as `CONTROL_PLANE_API_KEY` (an OpenAI credential,
   unrelated to Zotero keys).
3. Create a profile that starts zotero-mcp over stdio, using your tunnel ID, and run it:

   ```bash
   export ZOTERO_LOCAL=true
   tunnel-client init --sample sample_mcp_stdio_local --profile zotero \
     --tunnel-id tunnel_0123456789abcdef0123456789abcdef \
     --mcp-command "zotero-mcp serve --transport stdio"
   tunnel-client doctor --profile zotero --explain
   tunnel-client run --profile zotero
   ```

   Use the full path to `zotero-mcp` if the tunnel client cannot find it, and run
   one `tunnel-client` per tunnel ID.
4. In ChatGPT, add an app in developer mode, choose **Tunnel** under
   **Connection** and select your tunnel. Keep `tunnel-client` running while you
   use it.

This route has not yet been tested end to end against a live ChatGPT account;
check that the tools are listed and a read-only search works. Whatever the tools
return is shared with OpenAI, and with write access configured they can change
your library.

## Public tunnel with a bearer token (ngrok)

For clients that can send the `Authorization` header (the
[HTTP clients above](#authenticated-http-clients)), a tunnel to a token-protected
server works from anywhere:

1. Set `ZOTERO_MCP_AUTH_TOKEN` and start the server on loopback (a tunnel does not
   need a LAN listener):

   ```bash
   zotero-mcp serve --transport streamable-http --host 127.0.0.1 --port 8000
   ```

2. In a second terminal: `ngrok http 8000 --host-header=rewrite`. The server
   refuses a `Host` header other than `localhost` or `127.0.0.1` (DNS-rebinding
   protection) with `421 Misdirected Request`, and ngrok otherwise forwards its
   public hostname. Instead of rewriting you can allow that hostname before
   starting the server:
   `export FASTMCP_HTTP_ALLOWED_HOSTS='["<random-string>.ngrok-free.app"]'`.
3. Point the client at the HTTPS forwarding URL plus `/mcp`, with the
   `Authorization: Bearer <token>` header. A request without it gets `401`.

The URL and any `session_id` are not credentials; the token is. Stop both
processes when you are done.

## Integrating with Cherry Studio

Go to Settings -> MCP Servers -> Edit MCP Configuration, and add the following:

```json
{
  "mcpServers": {
    "zotero": {
      "name": "zotero",
      "type": "stdio",
      "isActive": true,
      "command": "zotero-mcp",
      "args": [],
      "env": {
        "ZOTERO_LOCAL": "true"
      }
    }
  }
}
```

Then click "Save". Cherry Studio also provides a visual configuration method for general settings and tools selection.

## Integrating with Chorus.sh

[Chorus.sh](https://chorus.sh) is a popular multi-chatbot interface that configures MCP servers through an online preferences form rather than config files.
This would be one possible path to working with Zotero with chatbots other than Claude.

To set up Zotero MCP with Chorus.sh:

1. **Find your installation path**:
   - For `uv tool install`: `~/.local/bin/zotero-mcp` on macOS and Linux
   - For other methods: use `zotero-mcp setup-info` to get the exact path and configuration details

2. **Configure in Chorus.sh preferences**:
   - **Command**: Enter the full path to your zotero-mcp installation
   - **Arguments**: Leave empty (no custom --port or --host arguments needed unless set at config time)
   - **Environment (JSON)**: Take your environment configuration JSON (including outer brackets), remove newlines, and paste as a single line

3. **Example Environment JSON** (single line format):
   ```json
   {"ZOTERO_LOCAL": "true"}
   ```

Many other MCP consumers use similar configuration approaches with command path, arguments, and environment variables.

## Integrating with Autohand Code

After installing Zotero MCP, add a local read-only server with:

```bash
autohand mcp add zotero env ZOTERO_LOCAL=true zotero-mcp
```

Add `--scope project` after `add` to keep the server configuration in the current project. For hybrid or web API access, add the credentials described above to the `env` command. See [Autohand Code](https://github.com/autohandai/code-cli/) for current installation and CLI details.

## Using with Other MCP Clients

Zotero MCP works with any MCP-compatible client. You can start the server manually:

```bash
zotero-mcp serve --transport stdio
```

For HTTP-based clients, configure [authentication](#authenticated-http-clients)
before starting the server:

```bash
zotero-mcp serve --transport streamable-http --host localhost --port 8000
```

The `sse` transport is still accepted but deprecated.

## Available Tools

The full, current tool list is in [Tools](tools.md). Search, metadata, full text, collections, tags, notes, annotations, PDF reading, adding and editing items, and semantic search are all covered; some groups are opt-in via `ZOTERO_MCP_TOOLSETS`.

## Example Queries

Once connected, you can ask things like:

- "Search my library for papers on machine learning"
- "Find recent articles I've added about climate change"
- "Summarize the key findings from my paper on quantum computing"
- "Extract all PDF annotations from my paper on neural networks"
- "Search my notes and annotations for mentions of 'reinforcement learning'"
- "Show me papers tagged '#Arm' excluding those with '#Crypt' in my library"
- "Export the BibTeX citation for papers on machine learning"
- "Highlight the main claims in this paper and box its key figures"
- **"Find papers conceptually similar to deep learning in computer vision"** *(semantic search)*
- **"Papers that discuss topics similar to this abstract: [paste text]"** *(semantic search)*

Something not working? See [Troubleshooting](troubleshooting.md).
