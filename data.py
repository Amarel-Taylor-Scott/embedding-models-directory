"""Embedding Models Directory — curated registry.

A catalog of text embedding models — both hosted API models and open-weight
models you can self-host — used for semantic search, RAG, clustering, and
classification. Entries are public models catalogued with links — no weights or
third-party code are vendored here.

Each entry records: model name, provider/org, category (API vs open), embedding
dimensions, max input tokens (context), whether weights are open, license, a
short note, and links. Dimensions for models that support Matryoshka/variable
output are given at their default/native size. Curation is best-effort and
community-correctable via PRs; specs reflect public documentation at time of
writing — verify against the provider before relying on exact numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Category(Enum):
    api_proprietary = "api_proprietary"
    open_weight = "open_weight"
    multilingual = "multilingual"
    code = "code"
    multimodal = "multimodal"

    @property
    def label(self) -> str:
        return {
            "api_proprietary": "Hosted API (Proprietary)",
            "open_weight": "Open-Weight (Self-Hostable)",
            "multilingual": "Multilingual-First",
            "code": "Code Embeddings",
            "multimodal": "Multimodal (Text+Image)",
        }[self.value]


@dataclass(frozen=True)
class EmbeddingModel:
    name: str
    provider: str
    category: Category
    dims: int                 # default/native output dimensions (0 = variable/unknown)
    max_tokens: int           # max input context in tokens (0 = unknown)
    open_weights: bool        # True if weights are downloadable
    license: str              # "proprietary" for API-only
    note: str = ""
    homepage: str = ""
    repo: str = ""            # HF/Git repo for open-weight models
    matryoshka: bool = False  # supports truncatable / variable dimensions
    tags: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Registry — curated, public embedding models (links only; no weights vendored).
# ---------------------------------------------------------------------------
MODELS: list[EmbeddingModel] = [
    # --- Hosted API (proprietary) ---
    EmbeddingModel("text-embedding-3-large", "OpenAI", Category.api_proprietary, 3072, 8191,
                   False, "proprietary", note="Strong general-purpose; Matryoshka dimension reduction.",
                   homepage="https://platform.openai.com/docs/guides/embeddings",
                   matryoshka=True, tags=("general", "english")),
    EmbeddingModel("text-embedding-3-small", "OpenAI", Category.api_proprietary, 1536, 8191,
                   False, "proprietary", note="Cheaper/faster sibling of 3-large; Matryoshka.",
                   homepage="https://platform.openai.com/docs/guides/embeddings",
                   matryoshka=True, tags=("general", "cheap")),
    EmbeddingModel("embed-v3 (English)", "Cohere", Category.api_proprietary, 1024, 512,
                   False, "proprietary", note="Cohere Embed v3 with int8/binary compression support.",
                   homepage="https://docs.cohere.com/docs/cohere-embed", tags=("general", "compression")),
    EmbeddingModel("embed-multilingual-v3", "Cohere", Category.multilingual, 1024, 512,
                   False, "proprietary", note="100+ languages; search/classification input types.",
                   homepage="https://docs.cohere.com/docs/cohere-embed", tags=("multilingual",)),
    EmbeddingModel("voyage-3", "Voyage AI", Category.api_proprietary, 1024, 32000,
                   False, "proprietary", note="Long-context general embeddings; strong retrieval quality.",
                   homepage="https://docs.voyageai.com", tags=("long-context", "retrieval")),
    EmbeddingModel("voyage-code-3", "Voyage AI", Category.code, 1024, 32000,
                   False, "proprietary", note="Specialized for code retrieval.",
                   homepage="https://docs.voyageai.com", tags=("code", "retrieval")),
    EmbeddingModel("gemini-embedding-001", "Google", Category.api_proprietary, 3072, 2048,
                   False, "proprietary", note="Gemini embeddings; Matryoshka output sizes.",
                   homepage="https://ai.google.dev/gemini-api/docs/embeddings",
                   matryoshka=True, tags=("general",)),
    EmbeddingModel("mistral-embed", "Mistral", Category.api_proprietary, 1024, 8192,
                   False, "proprietary", note="Mistral's hosted text embedding model.",
                   homepage="https://docs.mistral.ai/capabilities/embeddings", tags=("general",)),
    EmbeddingModel("jina-embeddings-v3", "Jina AI", Category.multilingual, 1024, 8192,
                   True, "CC-BY-NC-4.0", note="Multilingual, task-LoRA, Matryoshka; weights available (non-commercial).",
                   homepage="https://jina.ai/embeddings",
                   repo="https://huggingface.co/jinaai/jina-embeddings-v3",
                   matryoshka=True, tags=("multilingual", "long-context")),

    # --- Open-weight (self-hostable) ---
    EmbeddingModel("bge-large-en-v1.5", "BAAI", Category.open_weight, 1024, 512,
                   True, "MIT", note="Popular open English retrieval embedding (FlagEmbedding).",
                   repo="https://huggingface.co/BAAI/bge-large-en-v1.5", tags=("english", "retrieval")),
    EmbeddingModel("bge-m3", "BAAI", Category.multilingual, 1024, 8192,
                   True, "MIT", note="Multi-lingual, multi-granularity; dense+sparse+ColBERT in one.",
                   repo="https://huggingface.co/BAAI/bge-m3", tags=("multilingual", "hybrid", "long-context")),
    EmbeddingModel("e5-large-v2", "Microsoft", Category.open_weight, 1024, 512,
                   True, "MIT", note="Text embeddings via weakly-supervised contrastive pretraining.",
                   repo="https://huggingface.co/intfloat/e5-large-v2", tags=("english", "retrieval")),
    EmbeddingModel("multilingual-e5-large", "Microsoft", Category.multilingual, 1024, 512,
                   True, "MIT", note="100-language E5 variant; strong multilingual retrieval.",
                   repo="https://huggingface.co/intfloat/multilingual-e5-large", tags=("multilingual",)),
    EmbeddingModel("gte-large", "Alibaba", Category.open_weight, 1024, 512,
                   True, "MIT", note="General Text Embeddings from Alibaba DAMO.",
                   repo="https://huggingface.co/thenlper/gte-large", tags=("english", "retrieval")),
    EmbeddingModel("gte-Qwen2-7B-instruct", "Alibaba", Category.open_weight, 3584, 32000,
                   True, "Apache-2.0", note="LLM-based embedding; top MTEB scores, large + long-context.",
                   repo="https://huggingface.co/Alibaba-NLP/gte-Qwen2-7B-instruct",
                   tags=("llm-based", "long-context", "sota")),
    EmbeddingModel("nomic-embed-text-v1.5", "Nomic AI", Category.open_weight, 768, 8192,
                   True, "Apache-2.0", note="Open, reproducible, long-context; Matryoshka dims.",
                   repo="https://huggingface.co/nomic-ai/nomic-embed-text-v1.5",
                   matryoshka=True, tags=("open", "long-context")),
    EmbeddingModel("mxbai-embed-large-v1", "Mixedbread AI", Category.open_weight, 1024, 512,
                   True, "Apache-2.0", note="Strong English model; supports binary/int8 quantization.",
                   repo="https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1",
                   tags=("english", "quantization")),
    EmbeddingModel("all-MiniLM-L6-v2", "Sentence-Transformers", Category.open_weight, 384, 256,
                   True, "Apache-2.0", note="Tiny, fast, ubiquitous baseline for prototypes.",
                   repo="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
                   tags=("small", "fast", "baseline")),
    EmbeddingModel("all-mpnet-base-v2", "Sentence-Transformers", Category.open_weight, 768, 384,
                   True, "Apache-2.0", note="Classic high-quality general SBERT model.",
                   repo="https://huggingface.co/sentence-transformers/all-mpnet-base-v2",
                   tags=("general", "baseline")),
    EmbeddingModel("Snowflake arctic-embed-l-v2.0", "Snowflake", Category.multilingual, 1024, 8192,
                   True, "Apache-2.0", note="Multilingual, long-context, MRL-trained retrieval model.",
                   repo="https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0",
                   matryoshka=True, tags=("multilingual", "long-context")),
    EmbeddingModel("stella_en_400M_v5", "Community (Dun Zhang)", Category.open_weight, 1024, 512,
                   True, "MIT", note="Compact high-MTEB English model; multiple dim options.",
                   repo="https://huggingface.co/dunzhang/stella_en_400M_v5",
                   matryoshka=True, tags=("english", "compact", "sota")),
    EmbeddingModel("nomic-embed-code", "Nomic AI", Category.code, 768, 2048,
                   True, "Apache-2.0", note="Open code-retrieval embedding model.",
                   repo="https://huggingface.co/nomic-ai/nomic-embed-code", tags=("code",)),
    EmbeddingModel("jina-embeddings-v2-base-code", "Jina AI", Category.code, 768, 8192,
                   True, "Apache-2.0", note="Code+docstring embeddings across 30 languages.",
                   repo="https://huggingface.co/jinaai/jina-embeddings-v2-base-code",
                   tags=("code", "long-context")),

    # --- Multimodal ---
    EmbeddingModel("CLIP ViT-L/14", "OpenAI", Category.multimodal, 768, 77,
                   True, "MIT", note="Foundational text+image joint embedding space.",
                   repo="https://github.com/openai/CLIP", tags=("image", "text", "zero-shot")),
    EmbeddingModel("SigLIP", "Google", Category.multimodal, 1152, 64,
                   True, "Apache-2.0", note="Sigmoid-loss CLIP variant; strong zero-shot.",
                   repo="https://huggingface.co/google/siglip-so400m-patch14-384",
                   tags=("image", "text")),
    EmbeddingModel("jina-clip-v2", "Jina AI", Category.multimodal, 1024, 8192,
                   True, "CC-BY-NC-4.0", note="Multilingual text-image embeddings, long text support.",
                   repo="https://huggingface.co/jinaai/jina-clip-v2",
                   tags=("image", "multilingual")),
    EmbeddingModel("nomic-embed-vision-v1.5", "Nomic AI", Category.multimodal, 768, 0,
                   True, "Apache-2.0", note="Vision encoder aligned to nomic-embed-text-v1.5 space.",
                   repo="https://huggingface.co/nomic-ai/nomic-embed-vision-v1.5",
                   tags=("image", "aligned")),
    EmbeddingModel("voyage-multimodal-3", "Voyage AI", Category.multimodal, 1024, 32000,
                   False, "proprietary", note="Interleaved text+image embeddings via API.",
                   homepage="https://docs.voyageai.com", tags=("image", "api")),
]
