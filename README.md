# ollama-mcp-server

Stdio MCP server in Rust for running **Antigravity in hybrid mode**: high-level reasoning and planning stay on cloud Gemini models, while file/log summarization, ripgrep search triage, diff review, snippet generation, and draft edits are offloaded to a local or self-hosted Ollama model (`gemma4:26b`, 256K context) with prefix-first KV-cache and `session_id` reuse.

## Build

```sh
cargo build --release
```

## Configure MCP (`~/.gemini/config/mcp_config.json`)

Merge [mcp_config.example.json](./mcp_config.example.json) into `~/.gemini/config/mcp_config.json` (`OLLAMA_BASE_URL` defaults to `http://localhost:11434`).

If your Ollama endpoint requires an `Authorization` header, choose one of:

- **OS Keyring (recommended on desktop Linux/GNOME, macOS, Windows)**: store the token once with:
  ```sh
  ./target/release/ollama-mcp-server --set-token
  ```
  and set `"OLLAMA_TOKEN_KEYRING": "1"` (or `"<service>:<user>"` for a custom slot; default is `ollama-mcp-server:default`). On Linux this uses the Freedesktop Secret Service (GNOME Keyring) over the user D-Bus session (`DBUS_SESSION_BUS_ADDRESS`, unlocked login keyring).
- **Token file (recommended for headless SSH/servers)**: set `"OLLAMA_TOKEN_FILE": "/path/to/ollama.token"`. If both are set, `OLLAMA_TOKEN_FILE` takes precedence.

```json
{
  "mcpServers": {
    "ollama": {
      "command": "/path/to/ollama-mcp-server/target/release/ollama-mcp-server",
      "args": [],
      "env": {
        "OLLAMA_BASE_URL": "https://ollama.example.com",
        "OLLAMA_TOKEN_KEYRING": "1",
        "OLLAMA_MODEL": "gemma4:26b",
        "OLLAMA_NUM_CTX": "262144",
        "OLLAMA_MAX_FILE_BYTES": "250000",
        "OLLAMA_KEEP_ALIVE": "48h",
        "OLLAMA_PRELOAD": "1"
      }
    }
  }
}
```

## Delegation Rules (`AGENTS.md`)

Copy [AGENTS.md](./AGENTS.md) into `~/.gemini/config/AGENTS.md` (global) or your repository root so the primary Gemini agent knows when to delegate tasks to the `ollama` MCP tools (`ollama_summarize`, `ollama_search_summarize`, `ollama_review_diff`, `ollama_draft_edit`, `ollama_generate_snippet`, `ollama_chat`, `ollama_preload_model`, `ollama_list_models`).
