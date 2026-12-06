"""Tests for byline.generate.run — mocked LLM, no server needed (PLAN step 4).

The context assembler is stubbed with synthetic ContextSections matching
CONDITION_SECTIONS (the real assembler needs the retrieval store); prompt
assembly, output layout, manifests, resume, and failure handling are all
exercised for real.
"""

import json
from pathlib import Path

import pytest

from byline.common.config import Settings
from byline.common.llm import ChatResult, LLMResponseError
from byline.generate.context import CONDITION_SECTIONS, ContextSection

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_PAIRS = ["06", "28"]


def _sections(condition: str) -> list[ContextSection]:
    return [
        ContextSection(
            name=name,
            purpose=f"purpose of {name}",
            content=f"content of {name} for pair 06",
            provenance=(
                ({"pair_id": "02", "channel": "semantic"},)
                if name != "target_interview"
                else ({"pair_id": "06"},)
            ),
            token_estimate=10,
        )
        for name in CONDITION_SECTIONS[condition]
    ]


@pytest.fixture
def world(tmp_path: Path):
    """Synthetic prompts dir + holdout config + fake context assembly."""
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "base.md").write_text("BASE RULES", encoding="utf-8")
    for name in ("condition_b.md", "condition_c.md", "condition_d.md"):
        (prompts / name).write_text(f"ADDENDUM {name}", encoding="utf-8")
    holdout = tmp_path / "holdout.json"
    holdout.write_text(json.dumps({"pairs": HOLDOUT_PAIRS}), encoding="utf-8")
    return {
        "prompts": prompts,
        "holdout": holdout,
        "out_dir": tmp_path / "generation",
    }


def _patch(monkeypatch, world, replies):
    """Patch generate.run's LLM + context assembly; record calls."""
    import byline.generate.run as mod

    calls: list[tuple[str, str]] = []

    def fake_chat_text(client, model, messages, **kwargs):
        calls.append(messages)
        reply = replies[len(calls) - 1]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return ChatResult(text=reply, prompt_tokens=100, completion_tokens=50, total_tokens=150)
        return reply

    def fake_assemble(pair, **kwargs):
        return {cond: _sections(cond) for cond in CONDITION_SECTIONS}

    monkeypatch.setattr(mod, "get_client", lambda s=None: None)
    monkeypatch.setattr(mod, "chat_text", fake_chat_text)
    monkeypatch.setattr(mod, "assemble_contexts", fake_assemble)
    return calls


SETTINGS = Settings(_env_file=None, llama_model="test-model")


class TestGenerateOne:
    def test_writes_article_and_manifest(self, world, monkeypatch):
        import byline.generate.run as mod

        calls = _patch(monkeypatch, world, ["TITLE\n\nBody paragraph."])
        manifest = mod.generate_one(
            "06", "B", out_dir=world["out_dir"], prompts_dir=world["prompts"], settings=SETTINGS
        )
        a = world["out_dir"] / "06" / "B" / "article.md"
        m = world["out_dir"] / "06" / "B" / "manifest.json"
        assert a.exists() and m.exists()
        assert a.read_text(encoding="utf-8") == "TITLE\n\nBody paragraph.\n"

        on_disk = json.loads(m.read_text(encoding="utf-8"))
        assert on_disk == manifest
        assert manifest["pair_id"] == "06"
        assert manifest["condition"] == "B"
        assert manifest["model"] == "test-model"
        assert manifest["thinking"] is False
        assert [s["name"] for s in manifest["sections"]] == list(CONDITION_SECTIONS["B"])
        # provenance: retrieved ids come from channel-carrying sections only
        assert "06" not in manifest["retrieved_pair_ids"]
        assert "02" in manifest["retrieved_pair_ids"]
        assert len(calls) == 1
        # messages are the assembled bundle's system+user
        assert calls[0][0]["role"] == "system"
        assert "BASE RULES" in calls[0][0]["content"]
        assert "ADDENDUM condition_b.md" in calls[0][0]["content"]

    def test_manifest_carries_usage_and_hash(self, world, monkeypatch):
        import byline.generate.run as mod
        from byline.generate.prompts import build_prompt

        reply = ChatResult(
            text="article text",
            prompt_tokens=5180,
            completion_tokens=812,
            total_tokens=5992,
        )
        _patch(monkeypatch, world, [reply])
        manifest = mod.generate_one(
            "06", "A", out_dir=world["out_dir"], prompts_dir=world["prompts"], settings=SETTINGS
        )
        assert manifest["prompt_tokens"] == 5180
        assert manifest["completion_tokens"] == 812
        assert manifest["total_tokens"] == 5992
        # sha matches the prompt actually sent
        bundle = build_prompt(_sections("A"), "A", prompts_dir=world["prompts"])
        assert manifest["prompt_sha256"] == bundle.prompt_sha256
        assert manifest["prompt_token_estimate"] == bundle.token_estimate

    def test_unknown_condition_raises(self, world, monkeypatch):
        import byline.generate.run as mod

        _patch(monkeypatch, world, ["x"])
        with pytest.raises(mod.GenerationError, match="unknown condition"):
            mod.generate_one(
                "06",
                "E",
                out_dir=world["out_dir"],
                prompts_dir=world["prompts"],
                settings=SETTINGS,
            )

    def test_llm_response_error_becomes_generation_error(self, world, monkeypatch):
        import byline.generate.run as mod

        _patch(monkeypatch, world, [LLMResponseError("model reply is empty", "")])
        with pytest.raises(mod.GenerationError, match="pair 06 condition A"):
            mod.generate_one(
                "06", "A", out_dir=world["out_dir"], prompts_dir=world["prompts"], settings=SETTINGS
            )
        # nothing written on failure
        assert not (world["out_dir"] / "06" / "A" / "article.md").exists()

    def test_is_done_requires_both_files_and_valid_manifest(self, world, monkeypatch):
        import byline.generate.run as mod

        _patch(monkeypatch, world, ["article text"])
        mod.generate_one(
            "06", "A", out_dir=world["out_dir"], prompts_dir=world["prompts"], settings=SETTINGS
        )
        assert mod.is_done(world["out_dir"], "06", "A")
        assert not mod.is_done(world["out_dir"], "06", "B")
        # corrupt manifest -> not done
        mp = world["out_dir"] / "06" / "A" / "manifest.json"
        mp.write_text("{not json", encoding="utf-8")
        assert not mod.is_done(world["out_dir"], "06", "A")


class TestRunHoldoutGeneration:
    def _run(self, world, monkeypatch, replies, **kw):
        import byline.generate.run as mod

        calls = _patch(monkeypatch, world, replies)
        summary = mod.run_holdout_generation(
            holdout_path=world["holdout"],
            out_dir=world["out_dir"],
            prompts_dir=world["prompts"],
            settings=SETTINGS,
            failures_path=world["out_dir"].parent / "failures.jsonl",
            progress=kw.pop("progress", None),
            **kw,
        )
        return summary, calls

    def test_generates_all_units(self, world, monkeypatch):
        n = len(HOLDOUT_PAIRS) * 4
        summary, calls = self._run(world, monkeypatch, ["article"] * n)
        assert summary["n_generated"] == n
        assert len(calls) == n
        assert not summary["failures"]
        for pair in HOLDOUT_PAIRS:
            for cond in "ABCD":
                assert (world["out_dir"] / pair / cond / "manifest.json").exists()

    def test_skip_done_resumes_and_force_regen(self, world, monkeypatch):
        import byline.generate.run as mod

        n = len(HOLDOUT_PAIRS) * 4
        summary, calls = self._run(world, monkeypatch, ["article"] * n)
        assert summary["n_generated"] == n
        # second run: everything skipped, no calls
        summary2, calls2 = self._run(world, monkeypatch, [])
        assert summary2["n_generated"] == 0
        assert len(summary2["skipped_done"]) == n
        assert not calls2
        # force: regenerates
        summary3, calls3 = self._run(world, monkeypatch, ["article"] * n, skip_done=False)
        assert summary3["n_generated"] == n
        assert len(calls3) == n
        # is_done spot check ties the runner to the resume predicate
        assert mod.is_done(world["out_dir"], HOLDOUT_PAIRS[0], "D")

    def test_condition_subset(self, world, monkeypatch):
        summary, calls = self._run(
            world, monkeypatch, ["x"] * (len(HOLDOUT_PAIRS) * 2), conditions=("A", "D")
        )
        assert summary["n_generated"] == len(HOLDOUT_PAIRS) * 2
        assert all(u["condition"] in ("A", "D") for u in summary["units"])

    def test_bad_condition_rejected(self, world, monkeypatch):
        import byline.generate.run as mod

        with pytest.raises(mod.GenerationError, match="unknown conditions"):
            mod.run_holdout_generation(
                holdout_path=world["holdout"],
                out_dir=world["out_dir"],
                prompts_dir=world["prompts"],
                conditions=("A", "Z"),
                settings=SETTINGS,
            )

    def test_failure_recorded_run_continues(self, world, monkeypatch):
        n = len(HOLDOUT_PAIRS) * 4
        replies = ["article"] * n
        replies[0] = LLMResponseError("model reply is empty", "")
        summary, _ = self._run(world, monkeypatch, replies)
        assert summary["n_generated"] == n - 1
        assert len(summary["failures"]) == 1
        f = summary["failures"][0]
        assert f["pair_id"] == HOLDOUT_PAIRS[0]
        assert f["condition"] == "A"
        assert "GenerationError" in f["error"] and "model reply is empty" in f["error"]
        on_disk = json.loads(
            (world["out_dir"].parent / "failures.jsonl").read_text(encoding="utf-8")
        )
        assert on_disk["pair_id"] == f["pair_id"]

    def test_unexpected_exception_survives(self, world, monkeypatch):
        import byline.generate.run as mod

        def boom(pair, condition, **kwargs):
            raise ValueError("synthetic bug")

        monkeypatch.setattr(mod, "get_client", lambda s=None: None)
        monkeypatch.setattr(
            mod,
            "assemble_contexts",
            lambda pair, **kw: {c: _sections(c) for c in CONDITION_SECTIONS},
        )
        monkeypatch.setattr(mod, "generate_one", boom)
        summary = mod.run_holdout_generation(
            holdout_path=world["holdout"],
            out_dir=world["out_dir"],
            prompts_dir=world["prompts"],
            settings=SETTINGS,
            failures_path=None,
        )
        assert summary["n_generated"] == 0
        assert len(summary["failures"]) == len(HOLDOUT_PAIRS) * 4
        assert all(f["error"] == "ValueError: synthetic bug" for f in summary["failures"])

    def test_empty_holdout_raises(self, tmp_path, monkeypatch):
        import byline.generate.run as mod

        holdout = tmp_path / "holdout.json"
        holdout.write_text(json.dumps({"pairs": []}), encoding="utf-8")
        with pytest.raises(mod.GenerationError, match="no holdout pairs"):
            mod.run_holdout_generation(
                holdout_path=holdout, prompts_dir=tmp_path, settings=SETTINGS
            )
