"""Embedding Models Directory — CLI.

Search, filter, and export a curated registry of text/multimodal embedding
models, and regenerate the README from it.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from __version__ import __version__
from data import MODELS, Category, EmbeddingModel


def _matches(m: EmbeddingModel, query: str) -> bool:
    q = query.lower()
    hay = " ".join([m.name, m.provider, m.note, m.category.value,
                    m.license, " ".join(m.tags)]).lower()
    return q in hay


def _to_dict(m: EmbeddingModel) -> dict:
    out = asdict(m)
    out["category"] = m.category.value
    out["tags"] = list(m.tags)
    return out


def _print_table(models: list[EmbeddingModel]) -> None:
    if not models:
        print("No models matched.")
        return
    width = max(len(m.name) for m in models)
    for m in sorted(models, key=lambda m: (m.category.value, m.name.lower())):
        openw = "🔓" if m.open_weights else "🔒"
        dims = f"{m.dims}d" if m.dims else "?"
        print(f"{openw} {m.name.ljust(width)}  {m.provider:<22} {dims:<7} [{m.category.label}]")


def cmd_list(args: argparse.Namespace) -> int:
    models = list(MODELS)
    if args.category:
        models = [m for m in models if m.category.value == args.category]
    if args.open:
        models = [m for m in models if m.open_weights]
    if args.api:
        models = [m for m in models if not m.open_weights]
    _print_table(models)
    print(f"\n{len(models)} model(s).")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    models = [m for m in MODELS if _matches(m, args.query)]
    _print_table(models)
    print(f"\n{len(models)} match(es) for {args.query!r}.")
    return 0


def cmd_categories(_: argparse.Namespace) -> int:
    counts: dict[str, int] = {}
    for m in MODELS:
        counts[m.category.label] = counts.get(m.category.label, 0) + 1
    width = max(len(k) for k in counts)
    for label in sorted(counts):
        print(f"{label.ljust(width)}  {counts[label]}")
    print(f"\n{len(counts)} categories, {len(MODELS)} models.")
    return 0


def cmd_stats(_: argparse.Namespace) -> int:
    openw = sum(1 for m in MODELS if m.open_weights)
    print(f"models:       {len(MODELS)}")
    print(f"open weights: {openw}")
    print(f"api-only:     {len(MODELS) - openw}")
    print(f"multimodal:   {sum(1 for m in MODELS if m.category is Category.multimodal)}")
    print(f"categories:   {len({m.category for m in MODELS})}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    rows = [_to_dict(m) for m in MODELS]
    if args.format == "json":
        print(json.dumps(rows, indent=2))
    else:
        import csv
        cols = ["name", "provider", "category", "dims", "max_tokens",
                "open_weights", "license", "repo", "homepage"]
        w = csv.writer(sys.stdout)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])
    return 0


def cmd_generate(_: argparse.Namespace) -> int:
    from report import generate
    readme = Path(__file__).parent / "README.md"
    readme.write_text(generate() + "\n", encoding="utf-8")
    print(f"Wrote {readme} ({len(MODELS)} models).")
    return 0


def cmd_version(_: argparse.Namespace) -> int:
    print(f"embedding-models-directory {__version__}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="emb-dir", description="Embedding Models Directory CLI")
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command")

    pl = sub.add_parser("list", help="List models")
    pl.add_argument("--category", choices=[c.value for c in Category])
    pl.add_argument("--open", action="store_true", help="Only open-weight models")
    pl.add_argument("--api", action="store_true", help="Only hosted/proprietary API models")
    pl.set_defaults(func=cmd_list)

    ps = sub.add_parser("search", help="Search name/provider/note/tags")
    ps.add_argument("query")
    ps.set_defaults(func=cmd_search)

    sub.add_parser("categories", help="List categories + counts").set_defaults(func=cmd_categories)
    sub.add_parser("stats", help="Registry statistics").set_defaults(func=cmd_stats)

    pe = sub.add_parser("export", help="Export the registry")
    pe.add_argument("--format", choices=["json", "csv"], default="json")
    pe.set_defaults(func=cmd_export)

    sub.add_parser("generate", help="Regenerate README.md").set_defaults(func=cmd_generate)
    sub.add_parser("version", help="Print version").set_defaults(func=cmd_version)
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not getattr(args, "command", None):
        parser.print_help()
        sys.exit(0)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
