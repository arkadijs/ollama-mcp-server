# Hybrid Model Delegation (`ollama` MCP Server)

Use the `ollama` MCP server (`gemma4:26b`, 256k context, ~80–90 tok/s) for low-level execution, search triage, diff review, and summarization tasks while keeping high-level reasoning, architecture, planning, and final verification in the primary Gemini session.

## Delegation Thresholds & Latency Rules (`gemma4:26b`, ~80–90 tok/s)

- **Warm up early**: Call `ollama_preload_model` in parallel with the first exploration command when starting a multi-file debugging or coding task to avoid cold-load latency.
- **Batch inputs & reuse KV cache**:
  - Prefer a single `ollama_summarize` call with multiple `file_paths` (up to 256k context) over sequential single-file calls.
  - Reuse `session_id` when doing multi-turn follow-ups (`ollama_summarize` -> `ollama_draft_edit` -> `ollama_chat`) on the same file(s) so files are not resent.
- **Keep mechanical checks fast**: `ollama_summarize`, `ollama_search_summarize`, `ollama_review_diff`, and `ollama_draft_edit` default to `think: false`; pass `num_predict` to cap output length when a brief check is enough, or pass `think: true` only when deeper local reasoning is needed.
- **When to delegate (`ollama`)**:
  - **Codebase search + triage (`ollama_search_summarize`)**: Multi-file regex/symbol searches where summarizing matches with exact `file:line` citations saves multiple `grep` + `read_file` turns.
  - **File & log summarization (`ollama_summarize`)**: Files > ~200 lines, >= 2 unfamiliar files at once, or build/test/crash logs > ~50 lines (use `filter_pattern` and `tail_lines` on noisy logs, and `start_line`/`end_line` when inspecting a known region).
  - **Code generation & edits (`ollama_generate_snippet` / `ollama_draft_edit`)**: New functions, unit tests, boilerplate, docstrings, or refactors >= ~20 lines. Pass `start_line`/`end_line` on large files and `format: "edit_file_json"` on `ollama_draft_edit` to get `{"target", "replacement"}` ready for `edit_file`.
  - **Pre-build / pre-commit sanity check (`ollama_review_diff`)**: Review non-trivial patches (`50+` lines or tricky refactors) via `repo_path`/`git_args` or `diff` for bugs, missed call sites, duplicated helpers, and tab/space consistency before building or committing.
  - **General local tasks (`ollama_chat`)**: Mechanical text transformations, format conversions, or quick follow-up Q&A on an active `session_id`.
- **When to keep in the cloud Gemini session**:
  - Targeted 1–15 line edits, exact single-step `grep` lookups, architectural decisions, multi-file planning, running builds/tests, and verifying correctness against actual file contents and command output.
  - Never report unverified outputs from `ollama` tools as verified facts without checking the resulting code or tests.
