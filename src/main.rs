mod ollama;
mod tools;

use std::env;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ollama::{
    DEFAULT_KEYRING_SERVICE, DEFAULT_KEYRING_USER, KeyringSpec, Ollama, parse_keyring_spec,
    store_token_in_keyring,
};
use serde_json::{Value, json};

const PROTOCOL_VERSIONS: [&str; 2] = ["2025-03-26", "2024-11-05"];

fn rpc_error(id: &Value, code: i64, message: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
}

fn dispatch(request: Value, ollama: &Ollama, catalog: &Value) -> Option<Value> {
    let id = &request["id"];
    let method = request["method"].as_str();
    if request["jsonrpc"].as_str() != Some("2.0")
        || method.is_none()
        || !(id.is_null() || id.is_string() || id.is_i64() || id.is_u64())
    {
        return Some(rpc_error(&Value::Null, -32600, "Invalid Request"));
    }
    let method = method.unwrap();
    if id.is_null() || method == "notifications/initialized" {
        return None;
    }
    let params = &request["params"];
    if !params.is_null() && !params.is_object() {
        return Some(rpc_error(id, -32602, "Expected params to be an object"));
    }

    let result = match method {
        "initialize" => {
            let version = params["protocolVersion"]
                .as_str()
                .filter(|version| PROTOCOL_VERSIONS.contains(version))
                .unwrap_or(PROTOCOL_VERSIONS[0]);
            json!({
                "protocolVersion": version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "ollama-mcp", "version": env!("CARGO_PKG_VERSION")}
            })
        }
        "ping" => json!({}),
        "tools/list" => json!({"tools": catalog}),
        "tools/call" => {
            let (text, is_error) = match tools::call(params, ollama) {
                Ok(text) => (text, false),
                Err(error) => (format!("Error: {error:#}"), true),
            };
            json!({"content": [{"type": "text", "text": text}], "isError": is_error})
        }
        _ => return Some(rpc_error(id, -32601, format!("Method not found: {method}"))),
    };
    Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

fn serve(input: impl BufRead, mut output: impl Write, ollama: &Ollama) -> Result<()> {
    let catalog = serde_json::from_str(include_str!("tools.json"))?;
    for line in input.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let response = match serde_json::from_str(&line) {
            Ok(request) => dispatch(request, ollama, &catalog),
            Err(error) => Some(rpc_error(
                &Value::Null,
                -32700,
                format!("Parse error: {error}"),
            )),
        };
        if let Some(response) = response {
            serde_json::to_writer(&mut output, &response)?;
            writeln!(output)?;
            output.flush()?;
        }
    }
    Ok(())
}

fn resolve_cli_keyring_spec(arg: Option<&str>) -> Result<KeyringSpec> {
    if let Some(raw) = arg {
        return parse_keyring_spec(raw)?
            .context("Keyring spec cannot be empty or disabled here; use '<service>:<user>'");
    }
    if let Ok(env_spec) = env::var("OLLAMA_TOKEN_KEYRING")
        && let Some(spec) = parse_keyring_spec(&env_spec)?
    {
        return Ok(spec);
    }
    Ok(KeyringSpec {
        service: DEFAULT_KEYRING_SERVICE.to_owned(),
        user: DEFAULT_KEYRING_USER.to_owned(),
    })
}

fn read_token_from_stdin() -> Result<String> {
    #[cfg(unix)]
    if io::stdin().is_terminal() {
        use nix::sys::termios::{LocalFlags, SetArg, tcgetattr, tcsetattr};
        let stdin = io::stdin();
        let original = tcgetattr(&stdin).context("Reading terminal attributes")?;
        let mut hidden = original.clone();
        hidden.local_flags.remove(LocalFlags::ECHO);
        tcsetattr(&stdin, SetArg::TCSANOW, &hidden).context("Disabling terminal echo")?;

        eprint!("Ollama token: ");
        let _ = io::stderr().flush();
        let mut line = String::new();
        let read_res = stdin.lock().read_line(&mut line);
        let _ = tcsetattr(&stdin, SetArg::TCSANOW, &original);
        eprintln!();
        read_res.context("Reading token from terminal")?;
        return Ok(line);
    }

    let mut buf = String::new();
    io::stdin()
        .read_to_string(&mut buf)
        .context("Reading token from stdin")?;
    Ok(buf)
}

fn print_help() {
    println!(
        "\
ollama-mcp-server {}
Stdio MCP server for Ollama.

Usage:
  ollama-mcp-server                  Run MCP stdio server
  ollama-mcp-server --set-token [service:user]
                                     Read token from stdin/TTY and store in OS keyring
  ollama-mcp-server --help           Show this help

Environment:
  OLLAMA_BASE_URL       Ollama base URL (default: http://localhost:11434)
  OLLAMA_TOKEN_FILE     Path to file containing Authorization header value
  OLLAMA_TOKEN_KEYRING  '1' (default '{}:{}') or '<service>:<user>'
  OLLAMA_MODEL          Default model (default: gemma4:26b)
  OLLAMA_NUM_CTX        Context window size (default: 262144)
  OLLAMA_MAX_FILE_BYTES Max file bytes per read (default: 250000)
  OLLAMA_KEEP_ALIVE     Model keep-alive (default: 48h)
  OLLAMA_PRELOAD        Preload model at startup ('1' or '0', default: 1)",
        env!("CARGO_PKG_VERSION"),
        DEFAULT_KEYRING_SERVICE,
        DEFAULT_KEYRING_USER
    );
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Some(first) = args.first().map(String::as_str) {
        match first {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--set-token" => {
                if args.len() > 2 {
                    bail!("Usage: ollama-mcp-server --set-token [service:user]");
                }
                let spec = resolve_cli_keyring_spec(args.get(1).map(String::as_str))?;
                let token = read_token_from_stdin()?;
                store_token_in_keyring(&spec, &token)?;
                eprintln!(
                    "Stored Ollama token in keyring '{}:{}'",
                    spec.service, spec.user
                );
                return Ok(());
            }
            other => bail!("Unknown argument: {other}. Run with --help for usage."),
        }
    }

    let ollama = Arc::new(Ollama::from_env()?);
    if ollama.config.preload {
        let background = Arc::clone(&ollama);
        std::thread::Builder::new()
            .name("ollama-preload".into())
            .spawn(move || {
                let config = &background.config;
                match background.preload(&config.model, background.active_num_ctx()) {
                    Ok(_) => eprintln!(
                        "[ollama-mcp] Preloaded {} (num_ctx={}, keep_alive={})",
                        config.model,
                        background.active_num_ctx(),
                        config.keep_alive
                    ),
                    Err(error) => eprintln!("[ollama-mcp] Background preload failed: {error:#}"),
                }
            })?;
    }
    serve(io::stdin().lock(), io::stdout().lock(), &ollama)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn stdio_serve_handles_initialize_tools_list_and_call() {
        let ollama = Ollama::for_tests(250_000);
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-03-26\"}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"ollama_review_diff\",\"arguments\":{\"diff\":\"\"}}}\n",
        );
        let mut out = Vec::new();
        serve(Cursor::new(input), &mut out, &ollama).unwrap();

        let lines: Vec<Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["result"]["protocolVersion"], "2025-03-26");
        let tools = lines[1]["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 8);
        assert_eq!(lines[2]["result"]["isError"], false);
        assert_eq!(lines[2]["result"]["content"][0]["text"], "No diff output.");
    }
}
