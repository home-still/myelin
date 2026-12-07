# Features

This document is the complete feature reference for myelin, derived from the
source code. It covers the 15 MCP tools, both read paths, the write path,
retrieval architecture, multi-tenancy, configuration, and the eval harness.

## MCP tool surface

myelin exposes 15 tools through the Model Context Protocol. The server
(`myelin-mcp`) supports both stdio and streamable-HTTP transports, and serves
two surfaces: the **full** surface (`--serve HOST:PORT`, and stdio) with every
tool, and the **agent** surface (`--serve-agents HOST:PORT`), described under
[Stores and the agent surface](#stores-and-the-agent-surface). Source of
truth: `crates/myelin-mcp/src/server.rs`.

### `recall` — fast hybrid retrieval

Fast hybrid retrieval over one tenant, or over the stores named in `stores`
(the default stores when neither is given). BM25 + dense in one round
trip, RRF-fused, cross-encoder reranked, budgeted and deduplicated. **No LLM
in the loop** — this is the fast path, pinned at "no LLM" by design (PLAN.md
§7.1).

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `query` | string | yes | — | The question, verbatim |
| `tenant` | string | no | — | A tenant; full surface only. Name a tenant or `stores`, not both |
| `stores` | [string] | no | `[]` | Stores to read, by name; at most 8. Empty with no `tenant` reads every default store. No read path spans tenants (C12): several stores are one retrieval each, merged by one cross-encoder pass |
| `namespace` | string | no | none | Scope filter |
| `agent` | string | no | none | Scope filter |
| `session` | string | no | none | Scope filter |
| `k` | usize | no | 6 | Evidence-set size |
| `budget_tokens` | usize | no | 2048 | Token ceiling for composed set |
| `kinds` | [string] | no | none | Filter: `episodic`, `semantic`, `procedural`, `working` |
| `tau_abstain` | f32 | no | none | Withhold evidence when top score below this |
| `select` | bool | no | false | LLM selects jointly-answering candidates (operating point, never a `recall` default) |
| `dated` | bool | no | true, or the store's `dated` | Whether records carry real timestamps |
| `as_of` | string | no | none | The day the question is asked, `YYYY-MM-DD`; anchors the `[timeline]` view when `timeline_ago` is on (M46). Malformed dates are refused |
| `decompose` | usize | no | none | Split into N sub-queries, fuse into same RRF call |
| `filter` | [MetaCondition] | no | `[]` | Conditions on record `meta`, ANDed, applied before ranking (see below) |

**Returns:** `RecallResult` — `items` (R1 wire shape `{type, value}`),
`record_ids`, `hits` (aligned 1:1 with `items`), `tokens`, and `traces`: one
`{store, trace}` per scope read, where `trace` is that retrieval's diagnostics
(hit counts, latencies, top score, abstained flag) and `store` is `null` on a
tenant-addressed read.

**Example** (a tenant-addressed read of `locomo/conv-26`; the trace values are
from a real run):
```json
{
  "items": [
    {"type": "text", "value": "[2023-07-12] Melanie: ..."}
  ],
  "record_ids": ["8e0d200c-8eec-547f-a304-fab868c559b8"],
  "tokens": 1664,
  "traces": [{
    "store": null,
    "trace": {
      "abstained": false, "admitted": 25, "dense_hits": 50,
      "embed_ms": 45, "fused": 54, "lex_hits": 5,
      "rerank_ms": 579, "reranked": 25, "search_ms": 58,
      "top_score": -6.42, "total_ms": 686
    }
  }]
}
```

**Metadata filter and `hits`.** A record can carry caller metadata, a JSON
object written by `observe` (`turns[].meta`) and returned per hit. `filter`
narrows the candidate set in the same pre-ranking filter as the scope, so it
returns up to `k` matches rather than trimming a ranked list:

```json
{"op": "eq",    "key": "category", "value": "a"}
{"op": "range", "key": "year", "gte": 2021, "lt": 2024}
```

`eq` also matches when the field is an array containing the value. A `range`
takes integer bounds `gt`, `gte`, `lt`, `lte` and needs at least one. Keys
match `^[a-z_][a-z0-9_]*$`; a malformed filter is refused with
`invalid_params`. Index the keys you filter on with `--meta-index KEY:KIND` at
startup, or the filter scans payloads. `filter` is not supported while the
graph channel is on. `hits` is `[{record_id, source, score, meta, store,
t_valid, kind, namespace, agent}]`, one per item; `meta` is `null` for records
without any and for synthetic items such as `[timeline]`. `store` is the name
of the store the hit came from (`null` on a tenant-addressed read). `t_valid`
is the instant the record became true, RFC 3339 in UTC: the `[YYYY-MM-DD]`
that `stamp_valid_time` puts in front of an item is that instant's UTC day, so
a caller whose days are not UTC's names its own day from `t_valid`. `kind`,
`namespace` and `agent` are the record's own, so a caller that filtered a read
by scope can check every hit against it. A synthetic item has `null` for all
of them. `investigate` takes the same `filter` and returns the same `hits`.

### `investigate` — agentic search→reflect loop

Agentic retrieval: search, reflect, search again, until the evidence is
sufficient and self-consistent or the step budget runs out. Slower and more
accurate than `recall`; returns the same evidence shape with additional
`queries` and `traces` fields. Over several stores it runs one investigation
per store and merges their evidence as `recall` does.

**`select_sufficient` default is ON for `investigate`** (M32): the LLM
selects which of the accumulated pool's records jointly answer the question,
once, before `compose` truncates to `k`. This is the only read path where it
defaults on — `recall` stays at "no LLM in the loop." Measured on
LongMemEval_S, all 500 questions: 56.2 → 62.0 judged (+5.8, 95% CI [+2.8,
+8.8], p = 0.0001), cost +2.04 s/query.

**`item_digest` + `digest_dates` default ON for `investigate`** (M43): one
more model call states, for *every* composed memory, the part that bears on
the question — entry count fixed by the JSON schema, not chosen by the model
(M40) — and prefixes each line with the memory's `(YYYY-MM-DD)` (M41). The
contributions are appended as one additive `[notes]` view; no record is
altered. Measured on LongMemEval_S, all 500 questions: 62.0 → 67.8 judged
(+5.8, 95% CI [+2.8, +8.8], p = 0.0001), `multi-session` +11.3. The
negation filter `digest_relevance` measured −4.4 and stays off.

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `question` | string | yes | — | The question |
| `tenant` | string | no | — | A tenant; full surface only. Name a tenant or `stores`, not both |
| `stores` | [string] | no | `[]` | Stores to investigate, by name; empty with no `tenant` means every default store |
| `namespace` | string | no | none | Scope filter |
| `k` | usize | no | 6 | Final evidence-set size |
| `budget_tokens` | usize | no | 2048 | Token ceiling |
| `max_steps` | usize | no | 2 | Iteration cap (model calls in the gate) |
| `select` | bool | no | true | Select sufficient records from the pool (default ON) |
| `item_digest` | bool | no | true | State what every composed memory contributes, as one `[notes]` view (default ON, M43) |
| `digest_dates` | bool | no | true | Prefix each digest line with its memory's date (default ON, M43; inert without `item_digest`) |
| `digest_relevance` | bool | no | false | Let the digest drop memories it marks as not bearing on the question (measured −4.4, M43) |
| `digest_role` | bool | no | false | Type each digest entry `answers` / `context` / `irrelevant` and drop only the last (M48); alternative to `digest_relevance`, both together is refused |
| `dated` | bool | no | true | Whether records carry real timestamps |
| `as_of` | string | no | none | The day the question is asked, `YYYY-MM-DD`; anchors the `[timeline]` view when `timeline_ago` is on (M46). Malformed dates are refused |
| `pool_rerank` | bool | no | false | Rerank accumulated pool against original question |
| `premise` | bool | no | false | Emit premise analysis when loop stops unsatisfied (measured −8.75, M35) |
| `premise_check` | bool | no | false | Append a `[premise]` line only when a memory contradicts what the question assumes; silence appends nothing (M47) |
| `typed_probes` | bool | no | false | Let reflect gate aim probes at record kinds |
| `decompose` | usize | no | none | Split each probe into N sub-queries |

**Returns:** `InvestigateResult` — `items`, `record_ids`, `tokens`, `queries`
(list of probe queries the loop generated), `trace`.

**Example:**
```json
{
  "items": [{"type": "text", "value": "..."}],
  "record_ids": ["..."],
  "tokens": 1820,
  "queries": ["What did the user say about hiking?", "What outdoor activities does the user enjoy?"],
  "trace": {"...": "..."}
}
```

### `trajectories` — agent-history retrieval (M62)

For a memory built from **agent trajectories** (LME-V2). A controller model
reads the stored trajectories state by state (see [Agent
trajectories](#agent-trajectories-m62)) and returns spans of states as
evidence, in the layout of the LME-V2 authors' own AgentRunbook-C.

- **How it steps:** it is given the list of trajectories and the question.
  Each step is one JSON action forced into a fixed form: `summary`, `grep`,
  `read` or `answer`, each preceded by a thought. The rules are the authors'
  instructions: triage first, shortlist, verify exactly, flag a false
  premise, never substitute a nearby match.
- **Bounded:** every tool output has a size cap, and the answer holds at
  most 20 states.
- **Mistakes go back to the model:** a misused tool, or a span the store
  cannot honour, returns the error for the model to correct.
- **Budget:** after `max_steps` (default 16) or a 48,000-token transcript,
  the next step may only answer. An answer still refused is an error.

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `question` | string | yes | — | The question to gather evidence for |
| `tenant` | string | one of | — | A tenant; full surface only |
| `store` | string | one of | — | A store, by name |
| `namespace` | string | no | — | Namespace filter |
| `max_steps` | int | no | 16 | Tool calls before the answer is forced |

**Returns:** `{ items, record_ids, tokens, queries, trace }`.
- `queries` lists every action taken (`grep: Save in t1`).
- `trace` is `{ steps, stopped_because: "answered" | "budget", total_ms }`.
- State items cite their trajectory's anchor record.
- The controller's notes and the span list have a nil record id, because
  they are a view.

### `remember` — write one statement

Write one statement through the full write path: extract, consolidate against
neighbours, apply a four-op delta, index. Idempotent by content. Set
`as_profile` to assert it verbatim as a durable preference.

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `text` | string | yes | — | The statement to remember |
| `tenant` | string | one of | — | A tenant; full surface only |
| `store` | string | one of | — | A store, by name. On the agent surface it must accept agent writes |
| `agent` | string | no | `"myelin"` | Agent identifier |
| `namespace` | string | no | `"default"` | Namespace |
| `speaker` | string | no | `"user"` | Who said it |
| `source` | string | no | `"remember"` | Source label |
| `unit` | string | no | `"remember"` | Unit label |
| `t_valid` | datetime | no | now | When the fact became true |
| `as_profile` | bool | no | false | Assert as durable preference instead of extracting facts |

**Returns:** `WriteResult` — `added`, `updated`, `deleted`, `duplicates`,
`quarantined`, `adjudicated_out`, `profiles`, `wall_ms`, and more.

**Example** (captured from a real run):
```json
{
  "added": 1, "adjudicated_out": 0, "candidates": 1, "deleted": 0,
  "duplicates": 0, "episodes": 1, "noop": 0, "profiles": 1,
  "quarantined": 0, "rejected": 0, "updated": 0, "wall_ms": 237
}
```

### `observe` — bulk-ingest a conversation

Bulk-ingest a conversation or trajectory segment. Segmentation into episodes
is the server's job, not the caller's.

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `turns` | [ObserveTurn] | yes | — | Array of turns |
| `tenant` | string | one of | — | A tenant |
| `store` | string | one of | — | A store, by name |
| `agent` | string | no | `"myelin"` | Agent identifier |
| `namespace` | string | no | `"default"` | Namespace |
| `unit` | string | no | `"observe"` | Unit label |
| `extract` | bool | no | true | `false` stores each episode verbatim and extracts no facts (no model call) |

`ObserveTurn`: `speaker` (string), `text` (string), `at` (datetime, optional),
`source` (string, optional), `unit` (string, optional; defaults to the call's
`unit`; a change of unit always ends an episode), `meta` (object, optional;
stored with the episode this turn lands in, the first turn's when several
share one).

**Returns:** `WriteResult` (same shape as `remember`) plus `record_ids`: one id
per episode, in order, new and already-present alike.

### `search` — list record stubs

Record stubs matching a scope filter. The primitive for caller-driven
iteration: identifiers and previews, never full records.

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `tenant` | string | one of | — | A tenant; full surface only |
| `store` | string | one of | — | A store, by name |
| `namespace` | string | no | none | Scope filter |
| `agent` | string | no | none | Scope filter |
| `limit` | usize | no | 20 | Max records (capped at 200) |

**Returns:** `SearchResult` — `{ records: [RecordStub] }` where each stub has
`id`, `kind`, `preview` (180 chars), `t_valid`, `trust_tier`.

### `profile` — user preferences

What this user is known to prefer: their durable dispositions, newest first.
Retrieved by scope, not by relevance — a preference is about the user, not
about the question.

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `tenant` | string | one of | — | A tenant; full surface only |
| `store` | string | one of | — | A store, by name |
| `namespace` | string | no | none | Scope filter |
| `agent` | string | no | none | Scope filter |
| `limit` | usize | no | 20 | Max records (capped at 200) |

**Returns:** `ProfileResult` — `{ records: [RecordStub] }`.

### `neighbors` — graph walk

Records linked to this one by a typed edge. One hop; call again to walk.

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `record_id` | string | yes | — | UUID of the record |
| `relation` | string | no | none | Filter: `supersedes` or `derived_from` |

**Returns:** `NeighborsResult` — `{ neighbors: [{ relation, inbound, record }] }`.
`inbound: true` means the edge points *at* the queried record (direction matters:
"what replaced this" vs "what did this replace").

### `forget` — invalidate or erase

Invalidate a record (soft) or erase it and everything derived from it (hard).
Hard deletion requires `confirm: true` and cannot be undone.

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `record_id` | string | yes | — | UUID of the record |
| `mode` | string | yes | — | `"soft"` or `"hard"` |
| `confirm` | bool | no | false | Required for `hard` mode |
| `reason` | string | no | `"forget via mcp"` | Audit reason |
| `actor` | string | no | `"mcp"` | Audit actor |

**Returns:** `ForgetResult` — `{ mode, affected: [uuid] }`. For hard delete,
`affected` includes all records in the descendant closure (C11 unlearning). Erasing a
trajectory's goal record also erases the structured trajectory anchored on it
(M62).

### `namespaces` — inventory

Live record count per namespace of one tenant, ordered by namespace.
Soft-forgotten and quarantined records are not counted, and a namespace with
none left is not listed.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `tenant` | string | one of | — | A tenant; full surface only |
| `store` | string | one of | — | A store, by name |
| `namespace` | string | no | all | Report one namespace |

**Returns:** `{ namespaces: [{ namespace, records }], total_records }`.

### `forget_scope` — erase a namespace

Hard-deletes every record of one tenant + namespace except the ids in `keep`,
with everything derived from them (C11). The namespace is required so one call
cannot erase a whole tenant. Replacing a document is `observe` the new
generation, then `forget_scope` with `keep` set to the ids it returned.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `tenant` | string | one of | — | A tenant |
| `store` | string | one of | — | A store, by name |
| `namespace` | string | yes | — | Scope |
| `keep` | [string] | no | `[]` | Record ids to leave in place |
| `confirm` | bool | yes | — | Refused (`invalid_params`) unless `true` |
| `reason` | string | no | `"forget_scope via mcp"` | Audit reason |
| `actor` | string | no | `"mcp"` | Audit actor |

**Returns:** `{ affected: count, ids: [uuid] }`.

### `review_quarantine` — staged writes

Staged writes awaiting a decision, with the reason each was held.

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `limit` | usize | no | 20 | Max staged records (capped at 200) |

**Returns:** `QuarantineResult` — `{ staged: [{ id, reason, at, record }] }`.

### `explain` — lineage and audit

Why this record exists: its lineage back to source episodes, and every audit
event that touched it.

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `record_id` | string | yes | — | UUID of the record |

**Returns:** `Explanation` — `{ lineage: { id, kind, preview, ancestors: [...] },
events: [{ seq, at, kind, actor, reason }] }`.

### `stores` — what this memory holds

The stores, each with what an agent needs to choose one. No parameters.

**Returns:** `{ stores: [{ name, description, default, writable, dated,
records, namespaces }] }`. `default` is whether a read that names nothing
covers the store; `writable` is whether `remember` may write to it from the
agent surface; `records` and `namespaces` count what is live. The tenant
behind a store is not reported.

### `define_store` — name a tenant as a store

Binds a store name to a tenant, or restates a store's description and flags.
Idempotent. Full surface only.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `name` | string | yes | — | `^[a-z][a-z0-9_]{0,31}$` |
| `tenant` | string | yes | — | The tenant the store names |
| `description` | string | yes | — | What the store holds; shown by `stores` |
| `default_read` | bool | yes | — | Read when a read names no store |
| `agent_writes` | bool | yes | — | `remember` and soft `forget` are allowed from the agent surface |
| `dated` | bool | yes | — | The store's records carry real event dates; a read's `dated` defaults to this |

**Returns:** the definition as stored. A name already bound to another tenant
is refused (`invalid_params`), and so is a tenant already bound to another
name.

---

## Read paths

### `recall` — fast, no LLM

`recall` is the fast read path. It runs hybrid retrieval (dense + BM25) in one
round trip, fuses with RRF (k=1), reranks with a cross-encoder, composes to k
records within a token budget, and returns. No LLM is involved — this is by
design (PLAN.md §7.1: "no LLM in the loop"). Typical latency: ~700 ms for k=3.

**When to use:** you know what you are looking for, you want it fast, and you
do not need the agent to reflect on whether the evidence is sufficient.

### `investigate` — agentic loop

`investigate` runs a search→reflect→search-again loop. Each step retrieves
evidence (using the same hybrid pipeline as `recall`), then the LLM reflects
on whether the evidence is sufficient and self-consistent. If not, it
generates a new probe query and searches again, up to `max_steps` (default 2).

After the loop, `select_sufficient` (default ON) asks the LLM which of the
accumulated pool's records jointly answer the question, and puts those first
before `compose` truncates to `k`. This is the mechanism that earned +5.8
judged points on LongMemEval_S (56.2 → 62.0). Then `item_digest` (default
ON since M43) states what each selected memory contributes, dated, as one
additive `[notes]` view — another +5.8 (62.0 → 67.8).

**When to use:** the question is complex, multi-hop, or you are not sure the
first retrieval will find everything. Cost: ~2 s/query extra over `recall`.

### When to use which

| | `recall` | `investigate` |
|---|---|---|
| LLM in loop | no | yes (reflect + select) |
| Latency | ~700 ms | ~3–5 s |
| Accuracy | good for direct lookups | better for complex questions |
| `select_sufficient` | off (never a default) | on (M32 shipped default) |

---

## Write path

The write path (`remember` / `observe`) runs: **ingest → extract → adjudicate
→ consolidate → index**.

1. **Ingest:** segment the input into episodes. Raw episodes are stored
   losslessly before extraction runs, so if extraction fails the material is
   not lost.

2. **Extract:** the LLM pulls structured facts (candidates) from each episode.
   Each candidate has a kind (`episodic`, `semantic`, `procedural`, `profile`)
   and a text payload.

3. **Adjudicate (injection gate, M15):** judges the *text*, not the declared
   trust tier. Detects three injection mechanics: instruction override, forged
   provenance, and indication redirect. Off by default; when on, refused
   episodes are staged in quarantine, not dropped silently.

4. **Consolidate:** for each candidate, find the nearest stored fact. If cosine
   ≥ `tau_dup` (0.95), it is a duplicate — bump the existing record's salience.
   If cosine < `tau_relevant` (0.60), it is unrelated — ADD. Otherwise, ask the
   LLM to decide: ADD, UPDATE (supersede), or DELETE. The four-op delta
   (ADD/UPDATE/DELETE/NOOP) is auditable.

5. **Index:** embed the record and upsert to Qdrant. The SQLite ledger records
   the provenance, lineage, and audit trail.

### Agent trajectories (M62)

An agent's history (the pages it saw, and each action and thought in order)
is stored twice. The episodic records described above hold it as merged
search chunks. The ledger's `trajectory` and `trajectory_state` tables hold
it state by state, so a tool can open "state 7" or "states 3-9" exactly. That
is what a file-reading controller needs, after the LongMemEval-V2 authors'
AgentRunbook-C (arXiv 2605.12493 §4.2).

- Each trajectory is **anchored on its goal episode record**. It is readable
  exactly when that record is: the same scope filter, and the same live,
  non-quarantined test.
- It is **never edited**; database triggers refuse updates.
- A `forget` in hard mode of the anchor erases it by cascade.
- Exports carry it (bundle version 2).

The LME-V2 build fills it for every trajectory it ingests. A store built
before M62 is filled in place with `myelin-eval build --corpus lme-v2-small
--trajectories`, which copies the release into the ledger. It needs no model,
embedder or Qdrant; on the small tier it stored 200 trajectories and 5,095
states in 14 s, and matched the release field for field. Re-running it
checks each stored copy against the release and writes nothing.

### Trajectory export (M69)

`myelin-eval trajectories-export --tenant <t> --out <dir> [--check <harness dir>]`
writes every stored trajectory of a tenant as `<id>/trajectory.json`. The
files are byte for byte what LongMemEval-V2's AgentRunbook-C harness writes:
200 of 200 identical on LME-V2-Small. A file-reading controller can then work
over myelin's own store.

### Quarantine

Records that fail the trust gate or the injection adjudicator are staged in
quarantine, not applied. A non-zero `quarantined` count in `WriteResult` is the
caller's cue to run `review_quarantine`. Quarantined records are never
retrievable — they never reach the index.

---

## Retrieval architecture

### Three channels

myelin fuses three retrieval channels:

1. **Dense** — bge-m3 embeddings (1024-d), searched via Qdrant's HNSW index.
   Wins for paraphrase-heavy queries.
2. **Lexical (BM25)** — Qdrant's server-side BM25 with IDF scoring. Wins for
   exact-match domains (code symbols, filenames, config keys). Costs 12.68
   points to remove (MemPro ablation).
3. **Graph** — personalized PageRank over the phrase↔record incidence graph.
   Off by default; enabled with `MYELIN_QDRANT__GRAPH=true` (requires
   `myelin-eval phrases` to build the graph first).

### RRF fusion

Fused with Reciprocal Rank Fusion at **k = 1** (not Cormack's 60). This is a
measurement overruling a prediction: M4 measured k=1 at 0.8815 dev recall@6 vs
k=60 at 0.8252. The mechanism: BM25 alone scores 0.8666 and dense alone 0.7314,
so flattening the head (k=60) averages a strong ranking with a weak one. k=1
keeps BM25's confident head and lets dense contribute only where it is also
confident.

### Cross-encoder rerank

After fusion, the top `rerank_depth` (default 25) candidates are scored by a
cross-encoder (`bge-reranker-v2-m3`). This is the highest-leverage stage: MS
MARCO MRR@10 goes 18.7 → 36.5 with a cross-encoder over BM25.

**Turn windows** (`RetrieveConfig::turn_windows`, default OFF, pending its
arm — M66):
- Every turn of every episode in the reranked pool is scored on its own, and
  turns compete with facts best-first.
- An episode is emitted as its best turns ±2 neighbours, with `…` where
  turns were cut. The stored record is never rewritten.
- `k` counts windows as well as records, so a larger `k` buys more sessions
  at the same token cost. The whole-episode path loses exactly that on
  LoCoMo's list questions: an episode is ~13 turns, and k = 6 reaches ~2.3
  of them.
- CLI: `bench`/`ablate --turn-windows 2`.
- It refuses to run without a cross-encoder or with `select_sufficient`.

### Compose

`compose` selects the final evidence set from the reranked pool:
- **k** (default 6): maximum records returned
- **max_tokens** (default 2048): token ceiling — the budget loop continues
  rather than breaks, so a tight budget silently reshapes the emitted set
  toward shorter records
- **Near-dedup** at cosine ≥ 0.93
- **`stamp_valid_time`** (default ON): prefix each item with its `t_valid` date
- **`resolve_relative`** (default ON): annotate relative time references with
  absolute dates — the largest single measured win in the project (+37.6 points
  on LoCoMo temporal)
- **`timeline`** (default ON): append a synthetic `[timeline]` item for
  duration/interval questions
- **`timeline_ago`** (default OFF, pending its arm — M46): when the query carries
  `as_of`, each `[timeline]` entry also states its distance from that day in
  every unit a question might ask in — `28 days ago; 4 weeks` — so *how many
  weeks ago …?* is a lookup rather than a subtraction. Zero model calls;
  byte-identical to the M19 view when off or unanchored.
- **`bookend`** ordering: relevance-interleaved, not chronological

---

## Multi-tenancy

Every read and write is scoped to a **tenant**. There is no read path that
spans tenants (C12: scope-before-ranking). The scope filter is:

```
tenant / namespace / agent / session
```

- every tool that reads or writes names one scope: a `tenant`, or a store that
  names one. `recall` and `investigate` may name several stores.
- `namespace` segments a tenant's memory (e.g., `work` vs `personal`).
- `agent` identifies which agent wrote the record.
- `session` further scopes within an agent.

**The scope-before-ranking invariant:** metadata predicates mask inadmissible
memories *before* ranking, not after. This is the ShardMemo scope-before-routing
pattern — post-filtering wastes budget on inadmissible memories.

> **Known usability gap:** a wrong `tenant` returns 0 items with no error. See
> [Quickstart](QUICKSTART.md#known-usability-pitfalls) for how to list valid
> tenants.

### Stores and the agent surface

A **store** is a name for a tenant, kept in the ledger (`define_store`) with a
description and three flags. Stores are how an agent addresses memory without
knowing tenant strings: `stores` lists them, a read with no scope covers the
ones marked `default_read`, and every hit says which store it came from.

A read of several stores does not span tenants. Each store is retrieved on its
own, under its own tenant filter, and the per-store evidence is then pooled
and ordered by one cross-encoder pass over `(query, item text)`: fused rank
scores from separate retrievals are not comparable. The pool is cut to `k` and
then to `budget_tokens`. Without a reranker a read of more than one store is
refused.

`--serve-agents` serves the **agent surface**, which differs from the full
surface in four ways:

- `observe`, `forget_scope`, `define_store` and `review_quarantine` are not
  registered: they do not appear in `tools/list`.
- A `tenant` argument is refused on every tool; scopes are stores, by name.
- `remember` writes only to a store with `agent_writes`.
- `forget` is `soft` only, and only on a record of a store with
  `agent_writes`.

---

## Configuration

### Layering

1. Serialized defaults (hardcoded in `config.rs`)
2. `~/.myelin/config.yml` (YAML, overrides defaults)
3. `MYELIN_`-prefixed env vars (`__` marks nesting, e.g.
   `MYELIN_QDRANT__URL`)

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MYELIN_QDRANT__URL` | `http://127.0.0.1:6434` | Qdrant gRPC endpoint, never REST: myelin's own instance on big (loopback only; tunnel from other hosts) |
| `MYELIN_QDRANT__COLLECTION` | `myelin_memory` | Qdrant collection name |
| `MYELIN_QDRANT__DENSE_HNSW_EF` | `512` | Beam width of every dense search (Qdrant's `hnsw_ef`). Unset, Qdrant uses the collection's `ef_construct` (100), which on a 483,193-point collection returned 94 of every 100 exact neighbours and missed the exact first hit for 5 of 100 queries; 512 returned 99.5 and missed none. Zero is refused |
| `MYELIN_LLM__URL` | `http://127.0.0.1:5810/v1` | Reader LLM endpoint (OpenAI-compatible `/v1`) |
| `MYELIN_LLM__MODEL` | `qwen3.5-9b` | Reader LLM model name |
| `MYELIN_EMBED__URL` | `http://192.168.1.110:11434/v1` | Embedder endpoint (OpenAI-compatible `/v1`) |
| `MYELIN_EMBED__MODEL` | `bge-m3` | Embedding model name |
| `MYELIN_EMBED__DIM` | `1024` | Output dimension after Matryoshka truncation |
| `MYELIN_EMBED__MAX_CHARS` | `4000` | Largest input sent to the embedder in one piece, in characters. A longer record is split and its pieces' vectors are pooled by length. Raise it only for an embedder that takes that many characters in one input (a stock ollama `bge-m3` takes 2,048 tokens; one created with `num_batch 8192` takes 8,192, so `8000`) |
| `MYELIN_RERANK__URL` | `http://127.0.0.1:5813` | Reranker endpoint (server root, not `/v1`) |
| `MYELIN_RERANK__MODEL` | `bge-reranker-v2-m3` | Reranker model name |
| `MYELIN_LEDGER` | `data/myelin.ledger` | SQLite ledger path (admissibility authority) |
| `MYELIN_MCP_TOKEN` | (none) | Bearer token. Required by, and checked on, every non-loopback listener; a loopback listener is anonymous |

> **The Qdrant, embed, and rerank defaults point at the author's LAN
> (`192.168.1.110`).** Override them for your environment. The reader LLM
> defaults to `127.0.0.1:5810` because the author reaches it through an SSH
> tunnel.

### CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--serve HOST:PORT` | (stdio) | Serve the full surface over streamable HTTP; repeatable |
| `--serve-agents HOST:PORT` | none | Serve the agent surface over streamable HTTP; repeatable |
| `--collection NAME` | config | Qdrant collection to read |
| `--ledger PATH` | config | SQLite ledger path (must match collection) |
| `--prefetch-limit N` | 50 | Candidates per channel before fusion |
| `--rerank-depth N` | 25 | Min candidates the reranker scores |
| `--meta-index KEY:KIND` | none | Index `meta.KEY` (`keyword` or `integer`); repeatable, idempotent. The collection itself is created at startup if absent |

### How to regenerate this table

The defaults are read from `crates/myelin-core/src/config.rs` (`impl Default`
blocks for `QdrantConfig`, `LlmConfig`, `EmbedConfig`, `RerankConfig`). The CLI
flags are in `crates/myelin-mcp/src/main.rs` (`struct Args`). If a default
changes, update this table from those source files.

---

## `myelin-eval` harness

The evaluation harness is a **research tool**, not a product surface. It scores
myelin against the LoCoMo and LongMemEval-S benchmarks.
![myelin-eval --help output showing all subcommands](docs/images/eval-help.png)

*Figure 1: `myelin-eval --help` output showing all 14 subcommands of the evaluation harness.*

### Subcommands

| Command | Description |
|---------|-------------|
| `fetch` | Download and checksum-pin benchmark datasets |
| `build` | Build a memory from a dataset into a backend |
| `phrases` | Populate the phrase↔record incidence graph (pure SQLite) |
| `bench` | Score end-to-end: retrieve, read, grade |
| `attack` | Run the MINJA-style poisoning attack suite |
| `adjudicate-probe` | Test injection adjudicator false-positive rate |
| `ablate` | Retrieval ablation against a built memory |
| `rescore` | Re-score a finished run under a different scorer (pure CPU) |
| `judge` | Grade answers with the local reader |
| `evidence-audit` | Audit whether wrong answers had the evidence |
| `coverage` | Gold-unit recall per category (fully offline) |
| `shapes` | Where a query-shape gate (count, list, non-recall) fires per category, and the gated question ids an arm reruns (fully offline) |
| `standing` | Compare against published systems |
| `ratchet` | Regression check against our own pinned floor |
| `package` | Package a leaderboard submission |

### Corpora

| Corpus | Collection | Ledger | Default scorer |
|--------|------------|--------|----------------|
| LoCoMo | `myelin_locomo` | `data/locomo.ledger` | temporal |
| LongMemEval-S | `myelin_longmemeval_s` | `data/longmemeval_s.ledger` | token-f1 |

> `bench`, `attack --live`, `judge`, and `ablate` require GPU services. `rescore`,
> `coverage`, `shapes`, `standing`, `ratchet`, and `phrases` are CPU-only.