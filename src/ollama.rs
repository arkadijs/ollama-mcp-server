use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use keyring::Entry;
use reqwest::blocking::Client;
use reqwest::header::{ACCEPT, AUTHORIZATION, HeaderValue};
use serde_json::{Value, json};

pub const DEFAULT_BASE_URL: &str = "http://localhost:11434";
pub const DEFAULT_MODEL: &str = "gemma4:26b";
pub const DEFAULT_NUM_CTX: u64 = 262_144;
pub const DEFAULT_KEEP_ALIVE: &str = "48h";
pub const DEFAULT_TIMEOUT: u64 = 600;
pub const DEFAULT_MAX_FILE_BYTES: usize = 250_000;
pub const DEFAULT_KEYRING_SERVICE: &str = "ollama-mcp-server";
pub const DEFAULT_KEYRING_USER: &str = "default";

const MAX_SESSIONS: usize = 32;
const MAX_SESSION_MESSAGES: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyringSpec {
    pub service: String,
    pub user: String,
}

pub struct Config {
    base_url: String,
    token_file: Option<PathBuf>,
    keyring: Option<KeyringSpec>,
    pub model: String,
    pub num_ctx: u64,
    pub keep_alive: Value,
    pub preload: bool,
    pub max_file_bytes: usize,
}

pub struct ChatRequest<'a> {
    pub model: &'a str,
    pub system_prompt: &'a str,
    pub user_prompt: &'a str,
    pub temperature: Option<f64>,
    pub think: Option<bool>,
    pub num_predict: Option<i64>,
    pub format: Option<Value>,
    pub session_id: Option<&'a str>,
    pub reset_session: bool,
}

#[derive(Default)]
struct SessionStore {
    counter: u64,
    entries: HashMap<String, SessionEntry>,
}

struct SessionEntry {
    messages: Vec<Value>,
    last_used: u64,
}

impl SessionStore {
    fn has(&self, session_id: &str) -> bool {
        self.entries.contains_key(session_id)
    }

    fn prepare_messages(
        &self,
        session_id: Option<&str>,
        system_prompt: &str,
        user_prompt: &str,
        reset: bool,
    ) -> Vec<Value> {
        if let Some(id) = session_id
            && !reset
            && let Some(entry) = self.entries.get(id)
        {
            let mut messages = entry.messages.clone();
            messages.push(json!({"role": "user", "content": user_prompt}));
            return messages;
        }

        let mut messages = Vec::with_capacity(2);
        if !system_prompt.is_empty() {
            messages.push(json!({"role": "system", "content": system_prompt}));
        }
        messages.push(json!({"role": "user", "content": user_prompt}));
        messages
    }

    fn commit(&mut self, session_id: &str, mut messages: Vec<Value>, assistant_reply: &str) {
        messages.push(json!({"role": "assistant", "content": assistant_reply}));

        // Preserve leading system + initial file/context exchange while bounding total history.
        while messages.len() > MAX_SESSION_MESSAGES && messages.len() >= 5 {
            let drain_start = if messages[0]["role"].as_str() == Some("system") {
                3
            } else {
                2
            };
            if drain_start + 2 <= messages.len() {
                messages.drain(drain_start..drain_start + 2);
            } else {
                break;
            }
        }

        if !self.entries.contains_key(session_id) && self.entries.len() >= MAX_SESSIONS {
            if let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| key.clone())
            {
                self.entries.remove(&oldest_key);
            }
        }

        self.counter = self.counter.wrapping_add(1);
        self.entries.insert(
            session_id.to_owned(),
            SessionEntry {
                messages,
                last_used: self.counter,
            },
        );
    }

    fn clear(&mut self, session_id: &str) {
        self.entries.remove(session_id);
    }
}

pub struct Ollama {
    pub config: Config,
    active_num_ctx: AtomicU64,
    cached_keyring_auth: Mutex<Option<HeaderValue>>,
    sessions: Mutex<SessionStore>,
    client: Client,
}

fn setting(name: &str, default: &str) -> String {
    env::var(name).unwrap_or_else(|_| default.to_owned())
}

fn number_setting(name: &str, default: u64) -> Result<u64> {
    setting(name, &default.to_string())
        .trim()
        .parse()
        .with_context(|| format!("{name} must be a nonnegative integer"))
}

fn token_file() -> Option<PathBuf> {
    env::var_os("OLLAMA_TOKEN_FILE")
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
}

pub fn parse_keyring_spec(raw: &str) -> Result<Option<KeyringSpec>> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "0" | "false" | "no"
        )
    {
        return Ok(None);
    }
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "1" | "true" | "yes"
    ) {
        return Ok(Some(KeyringSpec {
            service: DEFAULT_KEYRING_SERVICE.to_owned(),
            user: DEFAULT_KEYRING_USER.to_owned(),
        }));
    }
    let Some((service, user)) = trimmed.split_once(':') else {
        bail!("OLLAMA_TOKEN_KEYRING must be '1', '0', or '<service>:<user>'");
    };
    let (service, user) = (service.trim(), user.trim());
    if service.is_empty() || user.is_empty() {
        bail!("OLLAMA_TOKEN_KEYRING '<service>:<user>' must have non-empty service and user");
    }
    Ok(Some(KeyringSpec {
        service: service.to_owned(),
        user: user.to_owned(),
    }))
}

fn keyring_entry(spec: &KeyringSpec) -> Result<Entry> {
    Entry::new(&spec.service, &spec.user).map_err(|err| {
        if matches!(err, keyring::Error::NoDefaultStore) {
            if let Err(store_err) = Entry::store_status() {
                return anyhow::anyhow!(
                    "Keyring store unavailable ({store_err}). Ensure a Secret Service (GNOME Keyring) D-Bus session is running."
                );
            }
        }
        anyhow::Error::new(err)
            .context(format!("Opening keyring entry '{}:{}'", spec.service, spec.user))
    })
}

pub fn store_token_in_keyring(spec: &KeyringSpec, token: &str) -> Result<()> {
    let token = token.trim();
    if token.is_empty() {
        bail!("Ollama token is empty");
    }
    HeaderValue::from_str(token).context("Invalid Ollama Authorization header value")?;
    let entry = keyring_entry(spec)?;
    entry
        .set_password(token)
        .with_context(|| format!("Storing Ollama token in keyring '{}:{}'", spec.service, spec.user))
}

fn load_token_from_keyring(spec: &KeyringSpec) -> Result<String> {
    let entry = keyring_entry(spec)?;
    let token = entry
        .get_password()
        .with_context(|| {
            format!(
                "Reading Ollama token from keyring '{}:{}' (store it with `ollama-mcp-server --set-token`)",
                spec.service, spec.user
            )
        })?;
    let trimmed = token.trim().to_owned();
    if trimmed.is_empty() {
        bail!(
            "Ollama token in keyring '{}:{}' is empty",
            spec.service,
            spec.user
        );
    }
    Ok(trimmed)
}

impl Ollama {
    pub fn from_env() -> Result<Self> {
        let keep_alive = setting("OLLAMA_KEEP_ALIVE", DEFAULT_KEEP_ALIVE);
        let keep_alive = match keep_alive.trim().parse::<i64>() {
            Ok(seconds) => json!(seconds),
            Err(_) => json!(keep_alive.trim()),
        };
        let preload = setting("OLLAMA_PRELOAD", "1");
        let num_ctx = number_setting("OLLAMA_NUM_CTX", DEFAULT_NUM_CTX)?;
        let max_file_bytes = usize::try_from(number_setting(
            "OLLAMA_MAX_FILE_BYTES",
            DEFAULT_MAX_FILE_BYTES as u64,
        )?)
        .context("OLLAMA_MAX_FILE_BYTES overflows usize")?;

        let keyring = env::var("OLLAMA_TOKEN_KEYRING")
            .ok()
            .as_deref()
            .map(parse_keyring_spec)
            .transpose()?
            .flatten();

        let config = Config {
            base_url: setting("OLLAMA_BASE_URL", DEFAULT_BASE_URL)
                .trim_end_matches('/')
                .to_owned(),
            token_file: token_file(),
            keyring,
            model: setting("OLLAMA_MODEL", DEFAULT_MODEL),
            num_ctx,
            keep_alive,
            preload: !matches!(
                preload.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no"
            ),
            max_file_bytes,
        };
        let timeout = number_setting("OLLAMA_TIMEOUT", DEFAULT_TIMEOUT)?;
        let client = Client::builder()
            .timeout(Duration::from_secs(timeout))
            .user_agent("antigravity-ollama-mcp/0.2")
            .build()?;
        Ok(Self::with_client(config, client))
    }

    pub(crate) fn with_client(config: Config, client: Client) -> Self {
        let num_ctx = config.num_ctx;
        Self {
            config,
            active_num_ctx: AtomicU64::new(num_ctx),
            cached_keyring_auth: Mutex::new(None),
            sessions: Mutex::new(SessionStore::default()),
            client,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_tests(max_file_bytes: usize) -> Self {
        let config = Config {
            base_url: "http://127.0.0.1:9".to_owned(),
            token_file: None,
            keyring: None,
            model: DEFAULT_MODEL.to_owned(),
            num_ctx: DEFAULT_NUM_CTX,
            keep_alive: json!(DEFAULT_KEEP_ALIVE),
            preload: false,
            max_file_bytes,
        };
        let client = Client::builder()
            .timeout(Duration::from_secs(1))
            .build()
            .expect("test client");
        Self::with_client(config, client)
    }

    pub fn active_num_ctx(&self) -> u64 {
        self.active_num_ctx.load(Ordering::Relaxed)
    }

    pub fn has_session(&self, session_id: &str) -> bool {
        self.sessions
            .lock()
            .expect("session store poisoned")
            .has(session_id)
    }

    pub(crate) fn build_chat_payload(&self, req: &ChatRequest<'_>, messages: &[Value]) -> Value {
        let mut options = json!({"num_ctx": self.active_num_ctx()});
        if let Some(temperature) = req.temperature {
            options["temperature"] = json!(temperature);
        }
        if let Some(num_predict) = req.num_predict {
            options["num_predict"] = json!(num_predict);
        }

        let mut payload = json!({
            "model": req.model,
            "messages": messages,
            "stream": false,
            "keep_alive": self.config.keep_alive,
            "options": options,
        });
        if let Some(think) = req.think {
            payload["think"] = json!(think);
        }
        if let Some(format) = &req.format {
            payload["format"] = format.clone();
        }
        payload
    }

    fn load_auth_header(&self) -> Result<Option<HeaderValue>> {
        if let Some(token_file) = &self.config.token_file {
            let token = fs::read_to_string(token_file)
                .with_context(|| format!("Reading Ollama token file {}", token_file.display()))?;
            let token = token.trim();
            if token.is_empty() {
                bail!("Ollama token file is empty: {}", token_file.display());
            }
            let mut auth =
                HeaderValue::from_str(token).context("Invalid Ollama Authorization header")?;
            auth.set_sensitive(true);
            return Ok(Some(auth));
        }

        let Some(spec) = &self.config.keyring else {
            return Ok(None);
        };
        if let Some(cached) = self
            .cached_keyring_auth
            .lock()
            .expect("keyring cache poisoned")
            .clone()
        {
            return Ok(Some(cached));
        }

        let token = load_token_from_keyring(spec)?;
        let mut auth =
            HeaderValue::from_str(&token).context("Invalid Ollama Authorization header")?;
        auth.set_sensitive(true);
        *self
            .cached_keyring_auth
            .lock()
            .expect("keyring cache poisoned") = Some(auth.clone());
        Ok(Some(auth))
    }

    fn request(&self, path: &str, payload: Option<Value>) -> Result<Value> {
        let auth = self.load_auth_header()?;
        let url = format!("{}{path}", self.config.base_url);
        let mut request = match payload {
            Some(payload) => self.client.post(&url).json(&payload),
            None => self.client.get(&url),
        };
        if let Some(auth) = auth {
            request = request.header(AUTHORIZATION, auth);
        }
        let response = request
            .header(ACCEPT, "application/json")
            .send()
            .with_context(|| format!("Failed to reach Ollama at {url}"))?;
        let status = response.status();
        let body = response
            .bytes()
            .with_context(|| format!("Reading Ollama response from {url}"))?;
        if !status.is_success() {
            bail!(
                "Ollama HTTP {} from {url}: {}",
                status.as_u16(),
                String::from_utf8_lossy(&body)
            );
        }
        serde_json::from_slice(&body).with_context(|| format!("Invalid Ollama JSON from {url}"))
    }

    pub fn chat(&self, req: ChatRequest<'_>) -> Result<String> {
        let messages = {
            let mut store = self.sessions.lock().expect("session store poisoned");
            if req.reset_session
                && let Some(id) = req.session_id
            {
                store.clear(id);
            }
            store.prepare_messages(
                req.session_id,
                req.system_prompt,
                req.user_prompt,
                req.reset_session,
            )
        };

        let payload = self.build_chat_payload(&req, &messages);
        let response = self.request("/api/chat", Some(payload))?;
        let content = response["message"]["content"]
            .as_str()
            .map(str::to_owned)
            .context("Ollama /api/chat response is missing message.content")?;

        if let Some(session_id) = req.session_id {
            self.sessions
                .lock()
                .expect("session store poisoned")
                .commit(session_id, messages, &content);
        }
        Ok(content)
    }

    pub fn preload(&self, model: &str, num_ctx: u64) -> Result<Value> {
        let response = self.request(
            "/api/generate",
            Some(json!({
                "model": model,
                "stream": false,
                "keep_alive": self.config.keep_alive,
                "options": {"num_ctx": num_ctx}
            })),
        )?;
        self.active_num_ctx.store(num_ctx, Ordering::Relaxed);
        Ok(response)
    }

    pub fn list_models(&self) -> Result<Vec<String>> {
        let response = self.request("/api/tags", None)?;
        let models = response["models"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|entry| entry["name"].as_str())
            .filter(|name| !name.is_empty())
            .map(str::to_owned)
            .collect();
        Ok(models)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_chat_payload_includes_think_num_predict_and_format() {
        let ollama = Ollama::for_tests(250_000);
        let schema = json!({
            "type": "object",
            "properties": {"target": {"type": "string"}, "replacement": {"type": "string"}},
            "required": ["target", "replacement"]
        });
        let req = ChatRequest {
            model: "gemma4:26b",
            system_prompt: "sys",
            user_prompt: "usr",
            temperature: Some(0.1),
            think: Some(false),
            num_predict: Some(512),
            format: Some(schema.clone()),
            session_id: None,
            reset_session: false,
        };
        let msgs = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "usr"}),
        ];
        let payload = ollama.build_chat_payload(&req, &msgs);
        assert_eq!(payload["think"], json!(false));
        assert_eq!(payload["format"], schema);
        assert_eq!(payload["options"]["num_ctx"], json!(262_144));
        assert_eq!(payload["options"]["num_predict"], json!(512));
        assert_eq!(payload["options"]["temperature"], json!(0.1));
        assert_eq!(payload["keep_alive"], json!("48h"));
    }

    #[test]
    fn session_store_accumulates_reset_and_evicts_lru() {
        let mut store = SessionStore::default();
        let m1 = store.prepare_messages(Some("s1"), "sys", "u1", false);
        assert_eq!(m1.len(), 2);
        store.commit("s1", m1, "a1");
        assert!(store.has("s1"));

        let m2 = store.prepare_messages(Some("s1"), "sys", "u2", false);
        assert_eq!(m2.len(), 4);
        assert_eq!(m2[2]["content"], "a1");
        assert_eq!(m2[3]["content"], "u2");
        store.commit("s1", m2, "a2");

        // Reset starts fresh
        let reset_msgs = store.prepare_messages(Some("s1"), "sys", "fresh", true);
        assert_eq!(reset_msgs.len(), 2);

        // Fill up to MAX_SESSIONS + 1 and check oldest ("s1") is evicted unless touched
        for idx in 0..MAX_SESSIONS {
            let id = format!("extra-{idx}");
            let m = store.prepare_messages(Some(&id), "sys", "u", false);
            store.commit(&id, m, "a");
        }
        assert!(!store.has("s1"));
        assert!(store.has("extra-0"));
    }

    #[test]
    fn auth_header_is_none_by_default_and_loaded_when_token_file_configured() {
        let mut ollama = Ollama::for_tests(250_000);
        assert_eq!(DEFAULT_BASE_URL, "http://localhost:11434");
        assert!(ollama.load_auth_header().unwrap().is_none());

        let tmp = std::env::temp_dir().join("ollama_mcp_auth_test.token");
        fs::write(&tmp, "secret-key-xyz\n").unwrap();
        ollama.config.token_file = Some(tmp.clone());
        let hdr = ollama.load_auth_header().unwrap().unwrap();
        assert_eq!(hdr.to_str().unwrap(), "secret-key-xyz");
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn parse_keyring_spec_handles_booleans_and_custom_pairs() {
        assert_eq!(parse_keyring_spec("").unwrap(), None);
        assert_eq!(parse_keyring_spec("0").unwrap(), None);
        assert_eq!(parse_keyring_spec("false").unwrap(), None);
        assert_eq!(
            parse_keyring_spec("1").unwrap(),
            Some(KeyringSpec {
                service: DEFAULT_KEYRING_SERVICE.to_owned(),
                user: DEFAULT_KEYRING_USER.to_owned(),
            })
        );
        assert_eq!(
            parse_keyring_spec("true").unwrap(),
            Some(KeyringSpec {
                service: DEFAULT_KEYRING_SERVICE.to_owned(),
                user: DEFAULT_KEYRING_USER.to_owned(),
            })
        );
        assert_eq!(
            parse_keyring_spec("my-service:spark").unwrap(),
            Some(KeyringSpec {
                service: "my-service".to_owned(),
                user: "spark".to_owned(),
            })
        );
        assert!(parse_keyring_spec("missing-colon").is_err());
        assert!(parse_keyring_spec(":empty-service").is_err());
        assert!(parse_keyring_spec("empty-user:").is_err());
    }
}
