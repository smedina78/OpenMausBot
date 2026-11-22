#!/usr/bin/env node
// Provision the Ollama-local engine and the Craft `ca` MCP server into an
// OpenMausBot config. Idempotent: existing engines and servers are preserved.
// Usage: OMB_DATA_DIR=/some/dir node scripts/provision-ollama-local.mjs
import { mkdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const template = JSON.parse(readFileSync(join(root, "config.ollama-local.example.json"), "utf8"));
const dataDir = process.env.OMB_DATA_DIR || join(homedir(), ".openmausbot");
const configPath = join(dataDir, "config.json");

const current = existsSync(configPath) ? JSON.parse(readFileSync(configPath, "utf8")) : {};
const merged = {
  ...current,
  ...template,
  defaultModelSelection: template.defaultModelSelection,
  instances: { ...template.instances, ...(current.instances ?? {}), ollama: template.instances.ollama },
  mcpServers: { ...template.mcpServers, ...(current.mcpServers ?? {}), ca: template.mcpServers.ca },
  memory: { ...(current.memory ?? {}), ...template.memory, embeddings: template.memory.embeddings },
};
mkdirSync(dataDir, { recursive: true });
writeFileSync(configPath, `${JSON.stringify(merged, null, 2)}\n`, "utf8");
console.log(`provisioned ${configPath}`);

const expected = [
  { name: "qwen2.5-coder:14b", role: "primary / code" },
  { name: "DeepSeek-V4-Pro-Qwen3.5-9B", role: "reasoning fallback" },
  { name: "mistral-nemo:12b", role: "general" },
  { name: "phi4-mini:latest", role: "fast" },
  { name: "llama3.2:3b", role: "lightweight" },
  { name: "nomic-embed-text:latest", role: "embeddings" },
];
try {
  const response = await fetch("http://127.0.0.1:11434/api/tags", { signal: AbortSignal.timeout(4000) });
  const { models = [] } = await response.json();
  const names = models.map((model) => model.name);
  for (const model of expected) {
    const found = names.find((name) => name.includes(model.name));
    console.log(`${found ? "ok" : "MISSING"}\t${model.role}\t${found ?? model.name}`);
  }
  const missing = expected.filter((model) => !names.some((name) => name.includes(model.name)));
  if (missing.length) process.exitCode = 1;
} catch (error) {
  console.error(`Ollama preflight failed: ${error.message}`);
  process.exitCode = 1;
}
