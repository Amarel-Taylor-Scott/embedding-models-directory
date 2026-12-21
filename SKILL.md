---
name: embedding-models-directory
description: Pure-stdlib curated directory and CLI for text, code, multilingual, and multimodal embedding models across open-weight self-hostable models and hosted APIs with dimensions, context windows, Matryoshka support, and licenses.
---

# embedding-models-directory

Use this skill to list, filter (by category, open weights, Matryoshka support, or dimensions), search, export, and regenerate the curated directory of text, code, multilingual, and multimodal embedding models (`emb-dir` / `python3 main.py`).

## Guarantees and Scope

- Pure Python 3.10+ standard library runtime (`argparse`, `csv`, `dataclasses`, `enum`, `json`, `pathlib`): zero third-party runtime dependencies, zero vendored weights, and zero network calls.
- Schema-validated catalog (`data.py`): every `EmbeddingModel` record specifies `name`, `provider`, `category` (`api_proprietary`, `open_weight`, `multilingual`, `code`, `multimodal`), `dims`, `max_tokens`, `open_weights`, `license`, `matryoshka`, `note`, links, and `tags`.
- Deterministic `README.md` generation (`report.py` via `python3 main.py generate`) verified in CI via `git diff --exit-code README.md`.

## Deterministic CLI Workflow

```bash
# 1. List all embedding models or filter open-weight self-hostable models
python3 main.py list
python3 main.py list --open
python3 main.py list --category code

# 2. Search across model names, providers, dimensions, notes, and tags
python3 main.py search 384
python3 main.py search multilingual
python3 main.py stats

# 3. Export machine-readable JSON or CSV
python3 main.py export --format json
python3 main.py export --format csv > /tmp/embedding_models.csv

# 4. Regenerate README.md after updating data.py or report.py and run tests
python3 main.py generate
PYTHONPATH=. python3 -m pytest -q
```

## Continuous `0-100` Analog Confidence Integration

Compact `384-d` open-weight models (`all-MiniLM-L6-v2`) and Matryoshka-truncated cloud embeddings plug directly into `org-brain-generator`'s hybrid vector + SQLite FTS5 BM25 RRF retrieval engine, where cosine similarity is evaluated alongside continuous `0-100%` (`0-100`) Analog Confidence, Signal Strength, Freshness, and Contention scores calibrated around **`70%` (`70/100`) Default Usable Confidence** (`default_usable_confidence_0_100 = 70`), retaining sub-`70%` candidate embeddings in the manifold with their exact `0-100` score.

## Reference Files

- Generated catalog overview: [README.md](README.md)
- LLM discovery index: [llms.txt](llms.txt)
- Curated model registry: [data.py](data.py)
- License terms: [LICENSE](LICENSE)
