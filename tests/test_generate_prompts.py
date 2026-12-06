"""Tests for generate/prompts.py — PLAN Phase 5 step 3 acceptance.

Snapshot contract: condition prompts contain exactly the expected sections in
CONDITION_SECTIONS order, the base system text is identical across conditions,
addenda append cumulatively, and the user-message section ladder has the
prefix property (B = A + B-only blocks). Synthetic sections + real prompt
files; no servers, no spaCy.
"""

from pathlib import Path

import pytest

from byline.generate.context import CONDITION_SECTIONS, ContextSection, estimate_tokens
from byline.generate.prompts import (
    CONDITION_ADDENDA,
    TASK_INSTRUCTION,
    PromptError,
    build_prompt,
)

BASE = "BASE PROMPT TEXT."
ADDENDA_TEXT = {
    "condition_b.md": "ADDENDUM B: style layer.",
    "condition_c.md": "ADDENDUM C: cognitive layer.",
    "condition_d.md": "ADDENDUM D: narrative layer.",
}


@pytest.fixture
def prompts_dir(tmp_path):
    (tmp_path / "base.md").write_text(BASE, encoding="utf-8")
    for name, text in ADDENDA_TEXT.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


def _sections(condition: str) -> list[ContextSection]:
    return [
        ContextSection(
            name=name,
            purpose=f"purpose of {name}",
            content=f"content of {name}",
            provenance=(),
            token_estimate=estimate_tokens(f"content of {name}"),
        )
        for name in CONDITION_SECTIONS[condition]
    ]


def _bundles(prompts_dir):
    return {c: build_prompt(_sections(c), c, prompts_dir=prompts_dir) for c in "ABCD"}


def test_a_system_is_base_only(prompts_dir):
    bundle = build_prompt(_sections("A"), "A", prompts_dir=prompts_dir)
    assert bundle.system == BASE
    assert "ADDENDUM" not in bundle.system


def test_base_identical_across_conditions(prompts_dir):
    for bundle in _bundles(prompts_dir).values():
        assert bundle.system.startswith(BASE)


def test_addenda_cumulative_order(prompts_dir):
    expected = {
        "A": [BASE],
        "B": [BASE, ADDENDA_TEXT["condition_b.md"]],
        "C": [
            BASE,
            ADDENDA_TEXT["condition_b.md"],
            ADDENDA_TEXT["condition_c.md"],
        ],
        "D": [
            BASE,
            ADDENDA_TEXT["condition_b.md"],
            ADDENDA_TEXT["condition_c.md"],
            ADDENDA_TEXT["condition_d.md"],
        ],
    }
    bundles = _bundles(prompts_dir)
    for cond, parts in expected.items():
        assert bundles[cond].system == "\n\n".join(parts)
    # registry agrees with the additive map
    assert CONDITION_ADDENDA["D"] == ("condition_b.md", "condition_c.md", "condition_d.md")


def test_user_sections_exact_and_ordered(prompts_dir):
    for cond, bundle in _bundles(prompts_dir).items():
        headers = [
            line.removeprefix("## section: ")
            for line in bundle.user.splitlines()
            if line.startswith("## section: ")
        ]
        assert headers == list(CONDITION_SECTIONS[cond])
        assert bundle.section_names == tuple(CONDITION_SECTIONS[cond])


def test_purpose_and_content_present(prompts_dir):
    bundle = build_prompt(_sections("D"), "D", prompts_dir=prompts_dir)
    for name in CONDITION_SECTIONS["D"]:
        assert f"purpose of {name}" in bundle.user
        assert f"content of {name}" in bundle.user


def test_ladder_prefix_property(prompts_dir):
    """B's section blocks = A's blocks + B-only blocks; task closes every rung."""
    bundles = _bundles(prompts_dir)
    for cond in "ABCD":
        assert bundles[cond].user.endswith(TASK_INSTRUCTION)
    bodies = {c: bundles[c].user[: -len(TASK_INSTRUCTION)] for c in "ABCD"}
    for prev, nxt in zip("ABC", "BCD", strict=True):
        assert bodies[nxt].startswith(bodies[prev])


def test_messages_ready_for_chat(prompts_dir):
    bundle = build_prompt(_sections("B"), "B", prompts_dir=prompts_dir)
    assert [m["role"] for m in bundle.messages] == ["system", "user"]
    assert bundle.messages[0]["content"] == bundle.system
    assert bundle.messages[1]["content"] == bundle.user


def test_token_estimate_and_hash(prompts_dir):
    bundles = _bundles(prompts_dir)
    for bundle in bundles.values():
        assert bundle.token_estimate == estimate_tokens(bundle.system) + estimate_tokens(
            bundle.user
        )
    hashes = {c: b.prompt_sha256 for c, b in bundles.items()}
    assert len(set(hashes.values())) == 4  # every rung hashes differently
    again = _bundles(prompts_dir)
    assert {c: b.prompt_sha256 for c, b in again.items()} == hashes  # deterministic
    changed = build_prompt(
        [
            ContextSection(
                name="target_interview",
                purpose="p",
                content="DIFFERENT INTERVIEW",
                provenance=(),
                token_estimate=1,
            ),
            *_sections("A")[1:],
        ],
        "A",
        prompts_dir=prompts_dir,
    )
    assert changed.prompt_sha256 != bundles["A"].prompt_sha256


def test_unknown_condition_raises(prompts_dir):
    with pytest.raises(PromptError, match="unknown condition"):
        build_prompt([], "E", prompts_dir=prompts_dir)


@pytest.mark.parametrize(
    "sections,match",
    [
        (_sections("A")[:1], "expects sections"),  # missing section
        (_sections("B"), "expects sections"),  # wrong rung for condition
        (list(reversed(_sections("A"))), "expects sections"),  # wrong order
    ],
)
def test_section_mismatch_raises(prompts_dir, sections, match):
    with pytest.raises(PromptError, match=match):
        build_prompt(sections, "A", prompts_dir=prompts_dir)


def test_missing_prompt_file_raises(tmp_path):
    (tmp_path / "base.md").write_text(BASE, encoding="utf-8")  # no condition files
    with pytest.raises(PromptError, match="not found"):
        build_prompt(_sections("B"), "B", prompts_dir=tmp_path)


def test_empty_prompt_file_raises(prompts_dir):
    (prompts_dir / "base.md").write_text("   \n", encoding="utf-8")
    with pytest.raises(PromptError, match="empty"):
        build_prompt(_sections("A"), "A", prompts_dir=prompts_dir)


def test_real_repo_prompt_files_load():
    """The committed prompts/ dir satisfies the loader for the full ladder."""
    repo_dir = Path("prompts")  # pytest runs from the repo root (CONVENTIONS)
    for cond in "ABCD":
        bundle = build_prompt(_sections(cond), cond, prompts_dir=repo_dir)
        assert bundle.system  # non-empty assembly from real files
        for part in ("target_interview", "neighbor_examples"):
            assert f"## section: {part}" in bundle.user
    # real addenda exist for every cumulative entry
    for files in CONDITION_ADDENDA.values():
        for name in files:
            assert (repo_dir / name).exists()
