// Additive semantic recall: the FTS index stays authoritative; vectors live in their own table and are never merged into it.
import { createHash } from "node:crypto";
import { join } from "node:path";

import { semanticMemoryConfig } from "./config.ts";
import { withMessageDb } from "./message-db.ts";
import { isMemorySeed, memoryFilesOnDisk, readMemoryText, searchMemoryFiles, workspaceDir } from "./workspace.ts";

export type SemanticMemoryOptions = NonNullable<ReturnType<typeof semanticMemoryConfig>>;
type Fetch = typeof globalThis.fetch;

export interface SemanticPassage {
  source: "memory";
  label: string;
  snippet: string;
  at?: number;
  score: number;
}

interface StoredVector {
  path: string;
  vector: Uint8Array;
  snippet: string;
  mtime_ms: number;
}

/** Ollama serves embeddings on /api/embed; the chat instance is configured with a /v1 base URL. */
export function embedEndpoint(url: string): string {
  const base = url.trim().replace(/\/+$/, "").replace(/\/v1$/, "");
  return `${base}/api/embed`;
}

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const length = Math.min(a.length, b.length);
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < length; i += 1) {
    const left = a[i]!;
    const right = b[i]!;
    dot += left * right;
    normA += left * left;
    normB += right * right;
  }
  return normA && normB ? dot / Math.sqrt(normA * normB) : 0;
}

function snippet(text: string): string {
  return text.replace(/```/g, "'''").replace(/\s+/g, " ").trim().slice(0, 240);
}

export async function embedTexts(input: string | string[], options: SemanticMemoryOptions, fetchImpl: Fetch = fetch): Promise<number[][] | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), options.timeoutMs);
  try {
    const response = await fetchImpl(embedEndpoint(options.url), {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: options.model, input }),
      signal: controller.signal,
    });
    if (!response.ok) return null;
    const body = await response.json() as { embeddings?: number[][] };
    const expected = Array.isArray(input) ? input.length : 1;
    if (!Array.isArray(body.embeddings) || body.embeddings.length !== expected) return null;
    if (body.embeddings.some((vector) => !Array.isArray(vector) || !vector.length || vector.some((value) => !Number.isFinite(value)))) return null;
    return body.embeddings;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function ensureTable(): void {
  withMessageDb((db) => db.exec(`
    CREATE TABLE IF NOT EXISTS memory_embeddings (
      bot_id TEXT NOT NULL,
      path TEXT NOT NULL,
      model TEXT NOT NULL,
      dim INTEGER NOT NULL,
      vector BLOB NOT NULL,
      hash TEXT NOT NULL,
      mtime_ms INTEGER NOT NULL,
      snippet TEXT NOT NULL,
      PRIMARY KEY (bot_id, path, model)
    )
  `));
}

export interface IndexResult {
  indexed: number;
  removed: number;
}

/** Embeds only changed memory files; FTS indexing is left to its own path. */
export async function syncEmbeddings(botId: string, options: SemanticMemoryOptions, fetchImpl: Fetch = fetch): Promise<IndexResult> {
  ensureTable();
  const files = memoryFilesOnDisk(botId).filter((file) => file.path !== "memory/archive.md" && !file.path.startsWith("memory/log/"));
  const rows = withMessageDb((db) => db.prepare("SELECT path, hash FROM memory_embeddings WHERE bot_id = ? AND model = ?").all(botId, options.model)) as Array<{ path: string; hash: string }>;
  const known = new Map(rows.map((row) => [row.path, row.hash]));
  const onDisk = new Set(files.map((file) => file.path));
  const gone = rows.filter((row) => !onDisk.has(row.path)).map((row) => row.path);
  if (gone.length) {
    withMessageDb((db) => {
      const remove = db.prepare("DELETE FROM memory_embeddings WHERE bot_id = ? AND model = ? AND path = ?");
      for (const path of gone) remove.run(botId, options.model, path);
    });
  }
  const pending: Array<{ path: string; text: string; hash: string; mtimeMs: number }> = [];
  for (const file of files) {
    let text: string;
    try {
      text = readMemoryText(join(workspaceDir(botId), file.path));
    } catch {
      continue;
    }
    if (file.path === "MEMORY.md" && isMemorySeed(text)) continue;
    if (text.trim().length < 20) continue;
    const hash = createHash("sha256").update(text).digest("hex");
    if (known.get(file.path) === hash) continue;
    pending.push({ path: file.path, text, hash, mtimeMs: file.mtimeMs });
  }
  if (!pending.length) return { indexed: 0, removed: gone.length };
  const vectors = await embedTexts(pending.map((file) => file.text), options, fetchImpl);
  if (!vectors || vectors.length !== pending.length) return { indexed: 0, removed: gone.length };
  withMessageDb((db) => {
    const upsert = db.prepare(`
      INSERT INTO memory_embeddings (bot_id, path, model, dim, vector, hash, mtime_ms, snippet)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(bot_id, path, model) DO UPDATE SET
        dim = excluded.dim, vector = excluded.vector, hash = excluded.hash,
        mtime_ms = excluded.mtime_ms, snippet = excluded.snippet
    `);
    pending.forEach((file, index) => {
      const vector = new Float32Array(vectors[index]!);
      upsert.run(botId, file.path, options.model, vector.length, new Uint8Array(vector.buffer), file.hash, file.mtimeMs, snippet(file.text));
    });
  });
  return { indexed: pending.length, removed: gone.length };
}

function storedVector(blob: Uint8Array): Float32Array {
  const bytes = new Uint8Array(blob);
  return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
}

export function searchEmbeddings(botId: string, vector: readonly number[], options: SemanticMemoryOptions): SemanticPassage[] {
  ensureTable();
  const rows = withMessageDb((db) => db.prepare("SELECT path, vector, snippet, mtime_ms FROM memory_embeddings WHERE bot_id = ? AND model = ?").all(botId, options.model)) as unknown as StoredVector[];
  return rows
    .map((row) => ({ file: row.path, score: cosine(vector, storedVector(row.vector)), snippet: row.snippet, at: row.mtime_ms }))
    .filter((hit) => Number.isFinite(hit.score) && hit.score >= options.minScore)
    .sort((left, right) => right.score - left.score)
    .slice(0, options.limit)
    .map((hit) => ({ source: "memory" as const, label: hit.file, snippet: hit.snippet, at: hit.at, score: hit.score }));
}

/** Reciprocal-rank fusion keeps a file that FTS also found ahead of an equally similar file it did not. */
export function fuseWithFts(hits: readonly SemanticPassage[], ftsFiles: readonly string[], k = 60): SemanticPassage[] {
  return hits
    .map((hit, index) => {
      const ftsRank = ftsFiles.indexOf(hit.label);
      return { hit, score: 1 / (k + index + 1) + (ftsRank < 0 ? 0 : 1 / (k + ftsRank + 1)) };
    })
    .sort((left, right) => right.score - left.score)
    .map((entry) => entry.hit);
}

/** Async front half of a turn's recall. Returns null when the layer is off or the embedder is unreachable. */
export async function prepareSemanticRecall(memoryIds: readonly string[], message: string, options: SemanticMemoryOptions, fetchImpl: Fetch = fetch): Promise<SemanticPassage[] | null> {
  const query = message.trim().slice(0, 500);
  if (query.length < 8) return null;
  try {
    const [queryVector] = await embedTexts(query, options, fetchImpl) ?? [];
    if (!queryVector) return null;
    const passages: SemanticPassage[] = [];
    for (const id of memoryIds) {
      await syncEmbeddings(id, options, fetchImpl);
      const ftsFiles = searchMemoryFiles(id, query, 20).map((hit) => hit.file);
      passages.push(...fuseWithFts(searchEmbeddings(id, queryVector, options), ftsFiles));
    }
    const seen = new Set<string>();
    return passages.filter((passage) => !seen.has(passage.label) && seen.add(passage.label)).slice(0, options.limit);
  } catch {
    return null;
  }
}
