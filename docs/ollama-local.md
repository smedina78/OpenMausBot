# Local Ollama setup

This repository includes a template and an idempotent writer for a fully local
fleet: six Ollama models for chat, code and embeddings, plus the Craft `ca` MCP
server from `output_proyecto_craft`.

## Start

With Ollama already listening on `http://127.0.0.1:11434` and the six models
pulled, run from the repository root:

```sh
node scripts/provision-ollama-local.mjs   # merges into ~/.openmausbot/config.json
pnpm omb                                  # start the server; open the URL it prints
```

The writer preserves existing instances, MCP servers and other `memory`
settings; it only reapplies the `ollama` instance, the `qwen2.5-coder:14b`
default, the `memory.embeddings` layer and the `ca` server. Set
`OMB_DATA_DIR` to provision a different data directory instead. It also probes
`/api/tags` and prints `ok` or `MISSING` for each expected model, exiting non-zero
if one is absent.

## Models

| Model | Role |
|---|---|
| `qwen2.5-coder:14b` | primary: chat, code and tool calls |
| `DeepSeek-V4-Pro-Qwen3.5-9B` | reasoning fallback |
| `mistral-nemo:12b` | general |
| `phi4-mini` | fast |
| `llama3.2:3b` | lightweight |
| `nomic-embed-text` | embeddings |

The driver discovers chat models from Ollama's `/api/tags` through the `ollama`
catalog. `nomic-embed-text` is intentionally excluded from the chat picker
because its `nomic-bert` family identifies it as an embeddings model.

Memory recall stays authoritative on SQLite FTS5, but the local template turns
on the additive semantic layer with `memory.embeddings`: changed topic files are
embedded through `POST /api/embed` with `nomic-embed-text:latest`, and a note can
now be recalled by meaning even when the message shares no words with it. The
vectors live in their own `memory_embeddings` table and never replace an FTS
result; the block is omitted if Ollama is unreachable. Set `enabled: false` to
keep the old behavior. See [memory recall](memory.md#recall-before-each-turn).

Tool-heavy turns consume context quickly. If a turn hits the context limit,
give the coder model a larger window (a `qwen2.5-coder:14b-omb-32k` variant at
32 768 tokens was used for the MCP integration check) rather than changing model.

## Craft MCP bridge

`config.ollama-local.example.json` registers `ca` with the `ca-mcp` binary built
in `../output_proyecto_craft/target/release`. Edit that path there if your Craft
checkout lives elsewhere. A connection check is available from the running
server at `POST /api/mcp/servers/ca/test`; it should report the 24 tools exposed
by `ca`, including `gap.summary`.
