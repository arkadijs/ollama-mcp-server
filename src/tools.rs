use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::ollama::{ChatRequest, Ollama};

const MAX_SEARCH_BYTES: usize = 100_000;
const DEFAULT_SEARCH_CONTEXT_LINES: usize = 2;

pub const SHARED_SYSTEM_PROMPT: &str = "You are a fast, precise local software engineering assistant. Follow the task instructions at the end of the user message accurately and concisely, preserving exact identifiers, file paths, and formatting.";

const DEFAULT_DIFF_FOCUS: &str =
    "bugs, edge cases, missed call sites, duplicated logic, whitespace/tabs consistency";

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
enum DraftFormat {
    #[default]
    #[serde(rename = "text")]
    Text,
    #[serde(rename = "edit_file_json")]
    EditFileJson,
}

#[derive(Deserialize)]
#[serde(tag = "name", content = "arguments")]
enum Tool {
    #[serde(rename = "ollama_summarize")]
    Summarize {
        focus: Option<String>,
        text: Option<String>,
        #[serde(default)]
        file_paths: Vec<String>,
        start_line: Option<usize>,
        end_line: Option<usize>,
        filter_pattern: Option<String>,
        tail_lines: Option<usize>,
        think: Option<bool>,
        num_predict: Option<i64>,
        session_id: Option<String>,
        #[serde(default)]
        reset_session: bool,
        model: Option<String>,
    },
    #[serde(rename = "ollama_generate_snippet")]
    GenerateSnippet {
        specification: String,
        language: Option<String>,
        context: Option<String>,
        think: Option<bool>,
        num_predict: Option<i64>,
        session_id: Option<String>,
        #[serde(default)]
        reset_session: bool,
        model: Option<String>,
    },
    #[serde(rename = "ollama_draft_edit")]
    DraftEdit {
        instruction: String,
        file_path: Option<String>,
        start_line: Option<usize>,
        end_line: Option<usize>,
        code: Option<String>,
        #[serde(default)]
        format: DraftFormat,
        think: Option<bool>,
        num_predict: Option<i64>,
        session_id: Option<String>,
        #[serde(default)]
        reset_session: bool,
        model: Option<String>,
    },
    #[serde(rename = "ollama_review_diff")]
    ReviewDiff {
        diff: Option<String>,
        repo_path: Option<String>,
        #[serde(default)]
        git_args: Vec<String>,
        focus: Option<String>,
        think: Option<bool>,
        num_predict: Option<i64>,
        session_id: Option<String>,
        #[serde(default)]
        reset_session: bool,
        model: Option<String>,
    },
    #[serde(rename = "ollama_search_summarize")]
    SearchSummarize {
        pattern: String,
        #[serde(default)]
        paths: Vec<String>,
        glob: Option<String>,
        #[serde(default)]
        fixed_strings: bool,
        context_lines: Option<usize>,
        focus: Option<String>,
        think: Option<bool>,
        num_predict: Option<i64>,
        session_id: Option<String>,
        #[serde(default)]
        reset_session: bool,
        model: Option<String>,
    },
    #[serde(rename = "ollama_chat")]
    Chat {
        prompt: String,
        system_prompt: Option<String>,
        temperature: Option<f64>,
        think: Option<bool>,
        num_predict: Option<i64>,
        session_id: Option<String>,
        #[serde(default)]
        reset_session: bool,
        model: Option<String>,
    },
    #[serde(rename = "ollama_preload_model")]
    PreloadModel {
        model: Option<String>,
        num_ctx: Option<u64>,
    },
    #[serde(rename = "ollama_list_models")]
    ListModels {},
}

fn expand_home(path: &str) -> PathBuf {
    if let Some(after_tilde) = path.strip_prefix('~') {
        let (user, rest) = after_tilde.split_once('/').unwrap_or((after_tilde, ""));
        let home = if user.is_empty() {
            std::env::home_dir()
        } else {
            #[cfg(unix)]
            {
                nix::unistd::User::from_name(user)
                    .ok()
                    .flatten()
                    .map(|user| user.dir)
            }
            #[cfg(not(unix))]
            {
                None
            }
        };
        if let Some(home) = home {
            return home.join(rest.trim_start_matches('/'));
        }
    }
    PathBuf::from(path)
}

fn parse_line_range_token(token: &str) -> Option<(usize, Option<usize>)> {
    let token = token.strip_prefix('L').unwrap_or(token);
    if let Some((start_raw, end_raw)) = token.split_once('-') {
        let start = start_raw.parse::<usize>().ok()?.max(1);
        let end = end_raw
            .strip_prefix('L')
            .unwrap_or(end_raw)
            .parse::<usize>()
            .ok()?
            .max(1);
        Some((start, Some(end)))
    } else {
        let line = token.parse::<usize>().ok()?.max(1);
        Some((line, Some(line)))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct FileSpec {
    expanded: PathBuf,
    raw: String,
    start_line: Option<usize>,
    end_line: Option<usize>,
}

fn parse_file_spec(
    raw_path: &str,
    default_start: Option<usize>,
    default_end: Option<usize>,
) -> FileSpec {
    let direct = expand_home(raw_path);
    if direct.exists() {
        return FileSpec {
            expanded: direct,
            raw: raw_path.to_owned(),
            start_line: default_start,
            end_line: default_end,
        };
    }

    if let Some((base, suffix)) = raw_path.rsplit_once("#L")
        && let Some((start, end)) = parse_line_range_token(suffix)
    {
        return FileSpec {
            expanded: expand_home(base),
            raw: base.to_owned(),
            start_line: Some(start),
            end_line: end,
        };
    }

    if let Some((base, suffix)) = raw_path.rsplit_once(':')
        && !base.is_empty()
        && let Some((start, end)) = parse_line_range_token(suffix)
    {
        return FileSpec {
            expanded: expand_home(base),
            raw: base.to_owned(),
            start_line: Some(start),
            end_line: end,
        };
    }

    FileSpec {
        expanded: direct,
        raw: raw_path.to_owned(),
        start_line: default_start,
        end_line: default_end,
    }
}

fn validate_line_bounds(start_line: Option<usize>, end_line: Option<usize>) -> Result<()> {
    if let (Some(start), Some(end)) = (start_line, end_line)
        && start > end
    {
        bail!("start_line ({start}) must be <= end_line ({end})");
    }
    if start_line == Some(0) || end_line == Some(0) {
        bail!("Line numbers are 1-based and must be >= 1");
    }
    Ok(())
}

fn truncate_utf8(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], true)
}

fn read_file_spec(
    spec: &FileSpec,
    max_file_bytes: usize,
    filter_pattern: Option<&str>,
    tail_lines: Option<usize>,
) -> Result<String> {
    validate_line_bounds(spec.start_line, spec.end_line)?;
    let path = &spec.expanded;
    match fs::metadata(path) {
        Ok(metadata) if metadata.is_file() => {}
        Ok(_) => return Ok(format!("=== {} (NOT FOUND) ===", spec.raw)),
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(format!("=== {} (NOT FOUND) ===", spec.raw));
        }
        Err(error) => return Err(error).with_context(|| format!("Reading {}", path.display())),
    }

    let is_sliced = spec.start_line.is_some() || spec.end_line.is_some();
    let is_filtered = filter_pattern.is_some() || tail_lines.is_some();

    // Fast path for full-file reads: cap read directly and keep canonical header for KV-cache hits.
    if !is_sliced && !is_filtered {
        let mut bytes = Vec::new();
        File::open(path)
            .and_then(|file| {
                file.take((max_file_bytes + 1) as u64)
                    .read_to_end(&mut bytes)
            })
            .with_context(|| format!("Reading {}", path.display()))?;
        let mut header = format!("=== {} ===", path.display());
        if bytes.len() > max_file_bytes {
            bytes.truncate(max_file_bytes);
            header.push_str(&format!(" (truncated to {max_file_bytes} bytes)"));
        }
        return Ok(format!("{header}\n{}", String::from_utf8_lossy(&bytes)));
    }

    // Read larger cap when slicing/filtering a specific region or tailing a large log file.
    let read_cap = max_file_bytes.saturating_mul(8).max(2_000_000);
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| file.take((read_cap + 1) as u64).read_to_end(&mut bytes))
        .with_context(|| format!("Reading {}", path.display()))?;
    let raw_over_cap = bytes.len() > read_cap;
    if raw_over_cap {
        bytes.truncate(read_cap);
    }
    let full_text = String::from_utf8_lossy(&bytes);

    let mut header = format!("=== {} ===", path.display());
    let mut body = if is_sliced {
        let all_lines: Vec<&str> = full_text.lines().collect();
        let total = all_lines.len();
        let start = spec.start_line.unwrap_or(1).max(1);
        if total == 0 || start > total {
            header = format!(
                "=== {} (lines {start}-{} of {total}: past EOF) ===",
                path.display(),
                spec.end_line.unwrap_or(total)
            );
            String::new()
        } else {
            let end = spec.end_line.unwrap_or(total).min(total);
            header = format!("=== {} (lines {start}-{end} of {total}) ===", path.display());
            all_lines[start - 1..end].join("\n")
        }
    } else {
        full_text.into_owned()
    };

    if is_filtered {
        body = filter_and_tail(&body, filter_pattern, tail_lines)?;
        let mut notes = Vec::new();
        if filter_pattern.is_some() {
            notes.push("filtered".to_owned());
        }
        if let Some(n) = tail_lines {
            notes.push(format!("last {n} lines"));
        }
        header.push_str(&format!(" ({})", notes.join(", ")));
    }

    let (cropped, truncated) = truncate_utf8(&body, max_file_bytes);
    if truncated || raw_over_cap {
        header.push_str(&format!(" (truncated to {max_file_bytes} bytes)"));
    }
    Ok(format!("{header}\n{cropped}"))
}

fn run_piped_filter(program: &str, args: &[&str], input: &str) -> io::Result<std::process::Output> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let mut child_stdin = child.stdin.take();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            if let Some(mut stdin) = child_stdin.take() {
                let _ = stdin.write_all(input.as_bytes());
            }
        });
        child.wait_with_output()
    })
}

fn filter_and_tail(
    text: &str,
    filter_pattern: Option<&str>,
    tail_lines: Option<usize>,
) -> Result<String> {
    let filtered = if let Some(pattern) = filter_pattern.filter(|p| !p.is_empty()) {
        match run_piped_filter("rg", &["--color=never", "--line-number", "--", pattern], text) {
            Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).into_owned(),
            Ok(out) if out.status.code() == Some(1) => {
                return Ok("[No lines matched filter_pattern]".to_owned());
            }
            Ok(out) => bail!(
                "Invalid filter_pattern '{pattern}': {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                match run_piped_filter("grep", &["-nE", "--color=never", "--", pattern], text) {
                    Ok(out) if out.status.success() => {
                        String::from_utf8_lossy(&out.stdout).into_owned()
                    }
                    Ok(out) if out.status.code() == Some(1) => {
                        return Ok("[No lines matched filter_pattern]".to_owned());
                    }
                    Ok(out) => bail!(
                        "Invalid filter_pattern '{pattern}': {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ),
                    Err(grep_err) if grep_err.kind() == io::ErrorKind::NotFound => {
                        let matched: Vec<String> = text
                            .lines()
                            .enumerate()
                            .filter(|(_, line)| line.contains(pattern))
                            .map(|(idx, line)| format!("{}:{line}", idx + 1))
                            .collect();
                        if matched.is_empty() {
                            return Ok("[No lines matched filter_pattern]".to_owned());
                        }
                        matched.join("\n")
                    }
                    Err(grep_err) => return Err(grep_err).context("Running grep filter"),
                }
            }
            Err(err) => return Err(err).context("Running rg filter"),
        }
    } else {
        text.to_owned()
    };

    if let Some(limit) = tail_lines {
        if limit == 0 {
            return Ok(String::new());
        }
        let lines: Vec<&str> = filtered.lines().collect();
        let start = lines.len().saturating_sub(limit);
        Ok(lines[start..].join("\n"))
    } else {
        Ok(filtered.trim_end_matches('\n').to_owned())
    }
}

fn read_sorted_files(
    raw_paths: &[String],
    start_line: Option<usize>,
    end_line: Option<usize>,
    max_file_bytes: usize,
    filter_pattern: Option<&str>,
    tail_lines: Option<usize>,
) -> Result<String> {
    validate_line_bounds(start_line, end_line)?;
    let mut specs: Vec<FileSpec> = raw_paths
        .iter()
        .map(|raw| parse_file_spec(raw, start_line, end_line))
        .collect();
    specs.sort();
    specs.dedup();

    let rendered = specs
        .iter()
        .map(|spec| read_file_spec(spec, max_file_bytes, filter_pattern, tail_lines))
        .collect::<Result<Vec<_>>>()?;
    Ok(format!("Files:\n{}", rendered.join("\n\n")))
}

fn validate_git_args(args: &[String]) -> Result<()> {
    for arg in args {
        let lower = arg.to_ascii_lowercase();
        if lower == "--ext-diff"
            || lower == "--textconv"
            || lower.starts_with("--output")
            || lower.starts_with("--exec")
            || lower == "-x"
        {
            bail!("Disallowed git diff flag: {arg}");
        }
    }
    Ok(())
}

fn run_git_diff(repo_path: Option<&str>, git_args: &[String], max_bytes: usize) -> Result<String> {
    validate_git_args(git_args)?;
    let dir = repo_path.map(expand_home).unwrap_or_else(|| PathBuf::from("."));
    let output = Command::new("git")
        .current_dir(&dir)
        .args(["--no-pager", "diff", "--no-color", "--no-ext-diff"])
        .args(git_args)
        .output()
        .with_context(|| format!("Failed to run git diff in {}", dir.display()))?;

    if !output.status.success() {
        bail!(
            "git diff exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }

    let full = String::from_utf8_lossy(&output.stdout);
    let (cropped, truncated) = truncate_utf8(&full, max_bytes);
    if truncated {
        Ok(format!("{cropped}\n\n[diff truncated to {max_bytes} bytes]"))
    } else {
        Ok(cropped.to_owned())
    }
}

fn run_local_search(
    pattern: &str,
    raw_paths: &[String],
    glob: Option<&str>,
    fixed_strings: bool,
    context_lines: usize,
) -> Result<Option<String>> {
    if pattern.is_empty() {
        bail!("Search 'pattern' must not be empty.");
    }
    let expanded_paths: Vec<PathBuf> = if raw_paths.is_empty() {
        vec![PathBuf::from(".")]
    } else {
        let mut paths: Vec<PathBuf> = raw_paths.iter().map(|p| expand_home(p)).collect();
        paths.sort();
        paths.dedup();
        paths
    };

    let ctx_str = context_lines.to_string();
    let mut rg_cmd = Command::new("rg");
    rg_cmd.args([
        "--line-number",
        "--no-heading",
        "--color=never",
        "--max-filesize",
        "1M",
    ]);
    if context_lines > 0 {
        rg_cmd.args(["-C", &ctx_str]);
    }
    if fixed_strings {
        rg_cmd.arg("-F");
    }
    if let Some(glob) = glob.filter(|g| !g.is_empty()) {
        rg_cmd.args(["-g", glob]);
    }
    rg_cmd.arg("--").arg(pattern);
    for path in &expanded_paths {
        rg_cmd.arg(path);
    }

    let output = match rg_cmd.output() {
        Ok(output) => output,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let mut grep_cmd = Command::new("grep");
            grep_cmd.args(["-rnI", "--color=never"]);
            if context_lines > 0 {
                grep_cmd.args(["-C", &ctx_str]);
            }
            if fixed_strings {
                grep_cmd.arg("-F");
            } else {
                grep_cmd.arg("-E");
            }
            if let Some(glob) = glob.filter(|g| !g.is_empty() && !g.starts_with('!')) {
                grep_cmd.arg(format!("--include={glob}"));
            }
            grep_cmd.arg("--").arg(pattern);
            for path in &expanded_paths {
                grep_cmd.arg(path);
            }
            grep_cmd.output().context("Failed to execute rg or grep")?
        }
        Err(err) => return Err(err).context("Failed to execute rg"),
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    if stdout.trim().is_empty() {
        if output.status.code() == Some(1) {
            return Ok(None);
        }
        if !output.status.success() {
            bail!(
                "Search failed ({}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        return Ok(None);
    }

    let (cropped, truncated) = truncate_utf8(&stdout, MAX_SEARCH_BYTES);
    if truncated {
        Ok(Some(format!(
            "{cropped}\n\n[search output truncated to {MAX_SEARCH_BYTES} bytes]"
        )))
    } else {
        Ok(Some(cropped.to_owned()))
    }
}

fn nonempty(value: &Option<String>) -> Option<&str> {
    value.as_deref().filter(|text| !text.is_empty())
}

fn edit_file_json_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "target": { "type": "string" },
            "replacement": { "type": "string" }
        },
        "required": ["target", "replacement"],
        "additionalProperties": false
    })
}

fn build_summarize_prompt(
    file_paths: &[String],
    start_line: Option<usize>,
    end_line: Option<usize>,
    text: Option<&str>,
    filter_pattern: Option<&str>,
    tail_lines: Option<usize>,
    focus: Option<&str>,
    max_file_bytes: usize,
    has_existing_session: bool,
) -> Result<String> {
    if text.is_none() && file_paths.is_empty() && !has_existing_session {
        bail!("Provide at least one of 'text' or 'file_paths' (or an active 'session_id').");
    }

    let mut sections = Vec::new();
    if !file_paths.is_empty() {
        sections.push(read_sorted_files(
            file_paths,
            start_line,
            end_line,
            max_file_bytes,
            filter_pattern,
            tail_lines,
        )?);
    }
    if let Some(raw_text) = text {
        let processed = if filter_pattern.is_some() || tail_lines.is_some() {
            filter_and_tail(raw_text, filter_pattern, tail_lines)?
        } else {
            raw_text.to_owned()
        };
        let (cropped, truncated) = truncate_utf8(&processed, max_file_bytes);
        if truncated {
            sections.push(format!(
                "Input text (truncated to {max_file_bytes} bytes):\n{cropped}"
            ));
        } else {
            sections.push(format!("Input text:\n{cropped}"));
        }
    }

    let mut task = String::from(
        "Task:\nSummarize the material concisely with exact technical details, symbols, and file paths.",
    );
    if let Some(focus) = focus {
        task.push_str(&format!("\nFocus: {focus}"));
    }
    sections.push(task);
    Ok(sections.join("\n\n"))
}

fn build_draft_edit_prompt(
    instruction: &str,
    file_path: Option<&str>,
    start_line: Option<usize>,
    end_line: Option<usize>,
    code: Option<&str>,
    format: DraftFormat,
    max_file_bytes: usize,
    has_existing_session: bool,
) -> Result<String> {
    let mut sections = Vec::new();
    if let Some(path) = file_path {
        sections.push(read_sorted_files(
            &[path.to_owned()],
            start_line,
            end_line,
            max_file_bytes,
            None,
            None,
        )?);
    } else if let Some(inline_code) = code {
        validate_line_bounds(start_line, end_line)?;
        let (cropped, truncated) = truncate_utf8(inline_code, max_file_bytes);
        if truncated {
            sections.push(format!(
                "Code (truncated to {max_file_bytes} bytes):\n{cropped}"
            ));
        } else {
            sections.push(format!("Code:\n{cropped}"));
        }
    } else if !has_existing_session {
        bail!("Provide either 'file_path' or 'code' (or an active 'session_id').");
    }

    let directive = match format {
        DraftFormat::Text => {
            "Task:\nReturn a focused replacement block or unified diff for the requested edit. Preserve unrelated code, comments, and formatting."
        }
        DraftFormat::EditFileJson => {
            "Task:\nReturn a JSON object {\"target\": \"...\", \"replacement\": \"...\"} where `target` is an exact, unique verbatim block copied from the source (including indentation and enough surrounding lines to be unique, without file headers) and `replacement` is its complete drop-in replacement."
        }
    };
    sections.push(format!("{directive}\nInstruction:\n{instruction}"));
    Ok(sections.join("\n\n"))
}

pub fn call(params: &Value, ollama: &Ollama) -> Result<String> {
    let arguments = match &params["arguments"] {
        Value::Null => json!({}),
        args => args.clone(),
    };
    if !arguments.is_object() {
        bail!("Tool arguments must be an object");
    }
    let tool = serde_json::from_value::<Tool>(json!({
        "name": params["name"],
        "arguments": arguments
    }))
    .context("Invalid tool call")?;

    let config = &ollama.config;
    let model_or_default = |model| nonempty(model).unwrap_or(&config.model);

    match tool {
        Tool::Summarize {
            focus,
            text,
            file_paths,
            start_line,
            end_line,
            filter_pattern,
            tail_lines,
            think,
            num_predict,
            session_id,
            reset_session,
            model,
        } => {
            let sid = nonempty(&session_id);
            let has_session = sid.is_some_and(|id| !reset_session && ollama.has_session(id));
            let user_prompt = build_summarize_prompt(
                &file_paths,
                start_line,
                end_line,
                nonempty(&text),
                nonempty(&filter_pattern),
                tail_lines,
                nonempty(&focus),
                config.max_file_bytes,
                has_session,
            )?;
            ollama.chat(ChatRequest {
                model: model_or_default(&model),
                system_prompt: SHARED_SYSTEM_PROMPT,
                user_prompt: &user_prompt,
                temperature: Some(0.1),
                think: think.or(Some(false)),
                num_predict,
                format: None,
                session_id: sid,
                reset_session,
            })
        }
        Tool::GenerateSnippet {
            specification,
            language,
            context,
            think,
            num_predict,
            session_id,
            reset_session,
            model,
        } => {
            let mut sections = Vec::new();
            if let Some(context) = nonempty(&context) {
                sections.push(format!("Context:\n{context}"));
            }
            let mut task = String::from(
                "Task:\nGenerate idiomatic code matching the specification and context. Keep explanations brief.",
            );
            if let Some(language) = nonempty(&language) {
                task.push_str(&format!("\nLanguage: {language}"));
            }
            task.push_str(&format!("\nSpecification:\n{specification}"));
            sections.push(task);

            ollama.chat(ChatRequest {
                model: model_or_default(&model),
                system_prompt: SHARED_SYSTEM_PROMPT,
                user_prompt: &sections.join("\n\n"),
                temperature: Some(0.2),
                think,
                num_predict,
                format: None,
                session_id: nonempty(&session_id),
                reset_session,
            })
        }
        Tool::DraftEdit {
            instruction,
            file_path,
            start_line,
            end_line,
            code,
            format,
            think,
            num_predict,
            session_id,
            reset_session,
            model,
        } => {
            let sid = nonempty(&session_id);
            let has_session = sid.is_some_and(|id| !reset_session && ollama.has_session(id));
            let user_prompt = build_draft_edit_prompt(
                &instruction,
                nonempty(&file_path),
                start_line,
                end_line,
                nonempty(&code),
                format,
                config.max_file_bytes,
                has_session,
            )?;
            let response_format = match format {
                DraftFormat::Text => None,
                DraftFormat::EditFileJson => Some(edit_file_json_schema()),
            };
            ollama.chat(ChatRequest {
                model: model_or_default(&model),
                system_prompt: SHARED_SYSTEM_PROMPT,
                user_prompt: &user_prompt,
                temperature: Some(0.1),
                think: think.or(Some(false)),
                num_predict,
                format: response_format,
                session_id: sid,
                reset_session,
            })
        }
        Tool::ReviewDiff {
            diff,
            repo_path,
            git_args,
            focus,
            think,
            num_predict,
            session_id,
            reset_session,
            model,
        } => {
            let sid = nonempty(&session_id);
            let has_session = sid.is_some_and(|id| !reset_session && ollama.has_session(id));
            let resolved_diff = if let Some(raw_diff) = &diff {
                if raw_diff.trim().is_empty() {
                    return Ok("No diff output.".to_owned());
                }
                let (cropped, truncated) = truncate_utf8(raw_diff, config.max_file_bytes);
                if truncated {
                    Some(format!(
                        "{cropped}\n\n[diff truncated to {} bytes]",
                        config.max_file_bytes
                    ))
                } else {
                    Some(cropped.to_owned())
                }
            } else if !has_session || repo_path.is_some() || !git_args.is_empty() {
                let git_diff =
                    run_git_diff(nonempty(&repo_path), &git_args, config.max_file_bytes)?;
                if git_diff.trim().is_empty() {
                    return Ok("No diff output.".to_owned());
                }
                Some(git_diff)
            } else {
                None
            };

            let mut sections = Vec::new();
            if let Some(diff_body) = resolved_diff {
                sections.push(format!("Diff:\n{diff_body}"));
            }
            let focus_text = nonempty(&focus).unwrap_or(DEFAULT_DIFF_FOCUS);
            sections.push(format!(
                "Task:\nReview the diff concisely. Cite exact file paths and hunk context for any actionable findings; say 'No issues found.' if clean.\nFocus: {focus_text}"
            ));

            ollama.chat(ChatRequest {
                model: model_or_default(&model),
                system_prompt: SHARED_SYSTEM_PROMPT,
                user_prompt: &sections.join("\n\n"),
                temperature: Some(0.1),
                think: think.or(Some(false)),
                num_predict,
                format: None,
                session_id: sid,
                reset_session,
            })
        }
        Tool::SearchSummarize {
            pattern,
            paths,
            glob,
            fixed_strings,
            context_lines,
            focus,
            think,
            num_predict,
            session_id,
            reset_session,
            model,
        } => {
            let ctx_lines = context_lines.unwrap_or(DEFAULT_SEARCH_CONTEXT_LINES);
            let Some(matches) = run_local_search(
                &pattern,
                &paths,
                nonempty(&glob),
                fixed_strings,
                ctx_lines,
            )?
            else {
                return Ok(format!("No matches found for pattern: {pattern}"));
            };

            let mut task = String::from(
                "Task:\nSummarize the search matches concisely. Always include exact `file:line` citations for key definitions, call sites, and findings.",
            );
            if let Some(focus) = nonempty(&focus) {
                task.push_str(&format!("\nFocus: {focus}"));
            }
            let user_prompt = format!("Search matches:\n{matches}\n\n{task}");

            ollama.chat(ChatRequest {
                model: model_or_default(&model),
                system_prompt: SHARED_SYSTEM_PROMPT,
                user_prompt: &user_prompt,
                temperature: Some(0.1),
                think: think.or(Some(false)),
                num_predict,
                format: None,
                session_id: nonempty(&session_id),
                reset_session,
            })
        }
        Tool::Chat {
            prompt,
            system_prompt,
            temperature,
            think,
            num_predict,
            session_id,
            reset_session,
            model,
        } => ollama.chat(ChatRequest {
            model: model_or_default(&model),
            system_prompt: nonempty(&system_prompt).unwrap_or(SHARED_SYSTEM_PROMPT),
            user_prompt: &prompt,
            temperature,
            think,
            num_predict,
            format: None,
            session_id: nonempty(&session_id),
            reset_session,
        }),
        Tool::PreloadModel { model, num_ctx } => {
            let model = model_or_default(&model);
            let num_ctx = num_ctx
                .filter(|&value| value != 0)
                .unwrap_or_else(|| ollama.active_num_ctx());
            let response = ollama.preload(model, num_ctx)?;
            let done = response.get("done").cloned().unwrap_or(Value::Bool(true));
            Ok(serde_json::to_string_pretty(&json!({
                "loaded": true,
                "model": model,
                "num_ctx": ollama.active_num_ctx(),
                "keep_alive": config.keep_alive,
                "done": done
            }))?)
        }
        Tool::ListModels {} => Ok(serde_json::to_string_pretty(&json!({
            "models": ollama.list_models()?,
            "default_model": config.model,
            "num_ctx": ollama.active_num_ctx()
        }))?),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ollama_mcp_test_{label}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn summarize_and_draft_edit_share_exact_leading_file_prefix() {
        let dir = unique_temp_dir("prefix");
        let file = dir.join("sample.rs");
        fs::write(&file, "fn alpha() -> i32 {\n    42\n}\n").unwrap();
        let path_str = file.to_string_lossy().into_owned();

        let sum_prompt = build_summarize_prompt(
            std::slice::from_ref(&path_str),
            None,
            None,
            None,
            None,
            None,
            Some("What does alpha return?"),
            250_000,
            false,
        )
        .unwrap();

        let edit_prompt = build_draft_edit_prompt(
            "Change 42 to 99",
            Some(&path_str),
            None,
            None,
            None,
            DraftFormat::EditFileJson,
            250_000,
            false,
        )
        .unwrap();

        let expected_prefix = format!(
            "Files:\n=== {} ===\nfn alpha() -> i32 {{\n    42\n}}\n\n\nTask:\n",
            file.display()
        );
        assert!(sum_prompt.starts_with(&expected_prefix));
        assert!(edit_prompt.starts_with(&expected_prefix));
        assert!(sum_prompt.ends_with("Focus: What does alpha return?"));
        assert!(edit_prompt.ends_with("Instruction:\nChange 42 to 99"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_paths_sort_deterministically_and_slice_1_based_lines() {
        let dir = unique_temp_dir("slice");
        let b_file = dir.join("b.txt");
        let a_file = dir.join("a.txt");
        fs::write(&b_file, "b1\nb2\nb3\nb4\n").unwrap();
        fs::write(&a_file, "a1\na2\na3\na4\n").unwrap();

        let p1 = build_summarize_prompt(
            &[
                b_file.to_string_lossy().into_owned(),
                a_file.to_string_lossy().into_owned(),
            ],
            None,
            None,
            None,
            None,
            None,
            None,
            250_000,
            false,
        )
        .unwrap();
        let p2 = build_summarize_prompt(
            &[
                a_file.to_string_lossy().into_owned(),
                b_file.to_string_lossy().into_owned(),
            ],
            None,
            None,
            None,
            None,
            None,
            None,
            250_000,
            false,
        )
        .unwrap();
        assert_eq!(p1, p2);

        // Slice lines 2..=3 verbatim without line-number prefixes in body
        let sliced = build_draft_edit_prompt(
            "Update b2",
            Some(&b_file.to_string_lossy()),
            Some(2),
            Some(3),
            None,
            DraftFormat::Text,
            250_000,
            false,
        )
        .unwrap();
        assert!(sliced.contains("(lines 2-3 of 4)"));
        assert!(sliced.contains("\nb2\nb3\n\nTask:\n"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn filter_and_tail_distills_logs() {
        let log = "info: boot\nerror: disk full\nwarn: retry\nerror: timeout\ninfo: done\n";
        let out = filter_and_tail(log, Some("error:"), Some(1)).unwrap();
        assert!(out.contains("4:error: timeout"), "unexpected output: {out}");
        assert!(!out.contains("disk full"));

        let nomatch = filter_and_tail(log, Some("fatal_nonexistent_xyz"), None).unwrap();
        assert_eq!(nomatch, "[No lines matched filter_pattern]");
    }

    #[test]
    fn search_summarize_short_circuits_on_no_match_and_finds_matches() {
        let dir = unique_temp_dir("search");
        let f = dir.join("lib.rs");
        fs::write(&f, "pub struct Widget {\n    pub count: usize,\n}\n").unwrap();
        let dir_str = dir.to_string_lossy().into_owned();

        let hit = run_local_search("struct Widget", std::slice::from_ref(&dir_str), Some("*.rs"), true, 1)
            .unwrap();
        assert!(hit.is_some());
        assert!(hit.unwrap().contains("lib.rs:1:"));

        let ollama = Ollama::for_tests(250_000);
        let no_match_res = call(
            &json!({
                "name": "ollama_search_summarize",
                "arguments": {
                    "pattern": "DEFINITELY_NOT_PRESENT_999",
                    "paths": [dir_str]
                }
            }),
            &ollama,
        )
        .unwrap();
        assert!(no_match_res.starts_with("No matches found for pattern:"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn review_diff_short_circuits_empty_and_rejects_unsafe_git_flags() {
        let ollama = Ollama::for_tests(250_000);
        let empty = call(
            &json!({
                "name": "ollama_review_diff",
                "arguments": { "diff": "   \n  " }
            }),
            &ollama,
        )
        .unwrap();
        assert_eq!(empty, "No diff output.");

        let unsafe_err = call(
            &json!({
                "name": "ollama_review_diff",
                "arguments": { "git_args": ["--output=/tmp/pwn"] }
            }),
            &ollama,
        )
        .unwrap_err();
        assert!(unsafe_err.to_string().contains("Disallowed git diff flag"));
    }
}
