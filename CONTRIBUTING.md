# Contributing

This is a curated directory of public **embedding models** (API + open-weight).
Listings are pointers to upstream models (name, provider, specs, links) — no
weights or third-party code are vendored.

## Add or update an entry

1. Edit [`data.py`](data.py) — add an `EmbeddingModel(...)` with accurate provider,
   category, dimensions, max context, open/proprietary, license, note, and link.
   Cite public docs; if unsure of an exact number, omit it (use 0) rather than guess.
2. Run `python main.py generate` to refresh `README.md`.
3. Run `pytest -q`.
4. Open a PR linking the model card / docs.

## Quality bar

- One-line factual notes; use `proprietary` for API-only models.
- `python main.py generate` must leave `README.md` unchanged in CI.
