"""Registry integrity + CLI smoke tests (pure stdlib, no network)."""

from __future__ import annotations

import json

import data
import report
import main as cli


def test_registry_nonempty():
    assert len(data.MODELS) >= 20


def test_unique_names():
    names = [m.name for m in data.MODELS]
    assert len(names) == len(set(names)), "duplicate model names"


def test_every_entry_has_link_and_fields():
    for m in data.MODELS:
        assert m.repo or m.homepage, f"{m.name} has no repo/homepage"
        assert isinstance(m.category, data.Category)
        assert m.provider.strip() and m.note.strip()
        assert m.license.strip()
        assert m.dims >= 0 and m.max_tokens >= 0


def test_report_generates_markdown():
    md = report.generate()
    assert md.startswith("<!-- AUTO-GENERATED")
    assert "# 🧬 Embedding Models Directory" in md
    for label in {m.category.label for m in data.MODELS}:
        assert f"### {label}" in md


def test_export_json_roundtrips():
    rows = [cli._to_dict(m) for m in data.MODELS]
    back = json.loads(json.dumps(rows))
    assert len(back) == len(data.MODELS)
    assert all("name" in r and "category" in r for r in back)


def test_cli_parser_builds():
    parser = cli.build_parser()
    ns = parser.parse_args(["list", "--open"])
    assert ns.func is cli.cmd_list and ns.open is True
    ns = parser.parse_args(["search", "bge"])
    assert ns.func is cli.cmd_search
