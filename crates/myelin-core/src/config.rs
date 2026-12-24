//! Configuration, layered exactly as the house pattern does
//! (`home-still/crates/hs-distill/src/config.rs`): serialized defaults, then
//! `~/.myelin/config.yml`, then `MYELIN_`-prefixed environment variables.
//!
//! `split("__")` makes nesting addressable from the environment, so the Qdrant
//! endpoint is `MYELIN_QDRANT__URL`.

use std::num::NonZeroU64;

use figment::{
    providers::{Env, Format, Serialized, Yaml},
    Figment,
};
use serde::{Deserialize, Serialize};

use crate::error::{MyelinError, Result};

/// Path of the config file, relative to the user's home directory.
pub const CONFIG_REL_PATH: &str = ".myelin/config.yml";

/// `MyelinConfig::default()` is deliberately usable as-is on this
/// workstation: every field points at something that exists, so a fresh
/// checkout can run the read path without writing a config file first.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MyelinConfig {
    pub qdrant: QdrantConfig,
    pub llm: LlmConfig,
    pub embed: EmbedConfig,
    pub rerank: RerankConfig,
    /// SQLite ledger. The authority for admissibility: Qdrant's payload is a
    /// projection that can lag, so every read re-checks here (I1–I3).
    pub ledger: String,
}

impl Default for MyelinConfig {
    fn default() -> Self {
        Self {
            qdrant: QdrantConfig::default(),
            llm: LlmConfig::default(),
            embed: EmbedConfig::default(),
            rerank: RerankConfig::default(),
            ledger: "data/myelin.ledger".into(),
        }
    }
}

/// The reader. Served directly by `llama-server`, not through llama-swap:
/// llama-swap runs strict swap (one model resident) and the write path needs
/// the reader and the embedder at the same time.
///
/// The default is localhost because `big` firewalls these ports; the
/// workstation reaches them through an SSH tunnel. See `ops/big/README.md`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmConfig {
    /// OpenAI-compatible `/v1` root.
    pub url: String,
    pub model: String,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:5810/v1".into(),
            model: "qwen3.5-9b".into(),
        }
    }
}

/// The cross-encoder. Separate `llama-server` for the same reason the reader
/// is: llama-swap is strict-swap, and the read path needs the embedder and
/// the reranker live at once.
///
/// `bge-reranker-v2-m3` Q8_0 is 606 MiB — small enough to co-reside with the
/// 6 GiB reader on a card that also hosts a live voice assistant, which is
/// the whole reason a 568M-parameter reranker was chosen over a 7B one. It
/// buys the largest single gain in the pipeline: MS MARCO MRR@10 goes
/// 18.7 → 36.5 with a cross-encoder over BM25 (`PLAN.md` §2 finding 2).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RerankConfig {
    /// Server root, *not* the `/v1` path: llama.cpp exposes `/v1/rerank`.
    pub url: String,
    pub model: String,
}

impl Default for RerankConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:5813".into(),
            model: "bge-reranker-v2-m3".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EmbedConfig {
    pub url: String,
    pub model: String,
    /// Output width after Matryoshka truncation. The served model emits 4096;
    /// 1024 is the `dense` channel `PLAN.md` §5.1 specifies, and it is 4x less
    /// storage per record. Changing this changes the embedder id and so
    /// invalidates a built memory (R3), which is the point.
    pub dim: u64,
    /// Largest input sent to the embedder in one piece, in characters; a
    /// longer record is split and its pieces' vectors pooled. Raise it only
    /// for an embedder that takes that many characters in one input. See
    /// [`crate::embed::remote::DEFAULT_MAX_EMBED_CHARS`].
    pub max_chars: usize,
}

impl Default for EmbedConfig {
    /// bge-m3 through ollama, not the Qwen3-Embedding-8B that M2 stood up.
    ///
    /// Three measured reasons, in order of weight:
    ///
    /// 1. `PLAN.md` §5.1 specifies the `dense` channel as **bge-m3, 1024-d**.
    ///    bge-m3 is 1024-d natively, so the Matryoshka truncation in
    ///    [`crate::embed::remote`] is not needed at all here.
    /// 2. VRAM. The 8B embedder costs 8,858 MiB. `big` is shared with a live
    ///    voice assistant (~2.6 GB) and with ollama, which its pipeline wakes
    ///    on demand (~5.6 GB); holding the 8B alongside both left 890 MiB
    ///    free, against an operator request to leave ~5 GB. bge-m3 is 1.2 GB
    ///    and is already resident in the process that keeps waking anyway.
    /// 3. ollama's port is reachable from the workstation; the direct
    ///    `llama-server` ports are firewalled and need an SSH tunnel.
    ///
    /// The dense channel is the *second* lever, not the first: MemPro's
    /// ablation costs 12.68 points for removing BM25 and 2.36 for removing
    /// the embedder. Whether Qwen3-Embedding-8B earns its 7.7 GB is an M4
    /// ablation question, and `ops/big/serve-models.sh MYELIN_EMBEDDER=qwen`
    /// stands it back up to answer it.
    fn default() -> Self {
        Self {
            url: "http://192.168.1.110:11434/v1".into(),
            model: "bge-m3".into(),
            dim: 1024,
            max_chars: crate::embed::remote::DEFAULT_MAX_EMBED_CHARS,
        }
    }
}

/// Default [`QdrantConfig::dense_hnsw_ef`]: the smallest beam measured there
/// that returns at least 99 of every 100 exact neighbours.
pub const DEFAULT_DENSE_HNSW_EF: NonZeroU64 = match NonZeroU64::new(512) {
    Some(beam) => beam,
    None => panic!("DEFAULT_DENSE_HNSW_EF is zero"),
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct QdrantConfig {
    /// gRPC endpoint, never REST — see [`crate::store::qdrant`]. The default is
    /// myelin's own Qdrant on big (`ops/big/myelin-qdrant.container`, gRPC
    /// :6434), which listens on 127.0.0.1 only: runs on big reach it directly,
    /// and any other host through `ssh -L 6434:127.0.0.1:6434 big`.
    pub url: String,
    pub collection: String,
    /// Beam width of every dense search (Qdrant's `hnsw_ef`).
    ///
    /// Left unset, Qdrant searches with the collection's `ef_construct`
    /// (100), and on a large collection that loses real neighbours. Measured
    /// on 483,193 points (bge-m3, cosine, `m` 16, a tenant filter keeping 78%
    /// of them), top 50 of 100 queries against exact search (home-still,
    /// 2026-11-26):
    ///
    /// | `hnsw_ef` | recall@50 | exact first hit returned | median |
    /// |---|---|---|---|
    /// | unset | 0.942 | 95/100 | 3 ms |
    /// | 128 | 0.958 | 95/100 | 4 ms |
    /// | 256 | 0.984 | 98/100 | 6 ms |
    /// | 512 | 0.995 | 100/100 | 10 ms |
    /// | 1024 | 0.999 | 100/100 | 15 ms |
    ///
    /// A missing neighbour is not a small loss here: fusion at `k = 1` hands
    /// the reranker about the first 12 of each channel, so a chunk the dense
    /// channel should have ranked 2nd and did not return is never scored.
    ///
    /// These medians are with the vectors in memory. Out of it one search
    /// took 1 to 2 s, so the graph is walked through a coarse copy that stays
    /// there (`coarse_copy` in [`crate::store::qdrant`]).
    ///
    /// A segment Qdrant has built no HNSW graph for is scanned exactly,
    /// whatever this says. Zero is refused when the config is read.
    pub dense_hnsw_ef: NonZeroU64,
}

impl Default for QdrantConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:6434".into(),
            collection: "myelin_memory".into(),
            dense_hnsw_ef: DEFAULT_DENSE_HNSW_EF,
        }
    }
}

impl MyelinConfig {
    pub fn load() -> Result<Self> {
        let config_path = dirs::home_dir()
            .unwrap_or_default()
            .join(CONFIG_REL_PATH);

        Figment::from(Serialized::defaults(Self::default()))
            .merge(Yaml::file(&config_path))
            .merge(Env::prefixed("MYELIN_").split("__"))
            .extract()
            .map_err(|e| MyelinError::Config(e.to_string()))
    }
}
