"""Phase 5 — prompt assembly: base + cumulative condition addenda (PLAN step 3).

The generation prompt for one held-out pair is a two-message chat:

- **system** = `prompts/base.md` + the condition's addenda, concatenated
  cumulatively (A: base only; B: + style; C: + cognitive; D: + narrative).
  The base text is byte-identical across conditions — only addenda differ,
  so any generation delta attributes to the added layer (SPEC §12).
- **user** = the condition's context sections rendered in
  ``CONTEXT_SECTIONS`` order (from :mod:`byline.generate.context`), followed by
  a fixed task instruction. Because new sections always append after the
  previous condition's blocks, condition B's user message is condition A's
  plus the B-only sections — the prompt ladder has the same prefix property
  as the section ladder.

Prompt files are versioned plain text (SPEC §9.2); this module adds no
templating — files are concatenated verbatim. Everything is deterministic:
``PromptBundle.prompt_sha256`` hashes system+user for the step-4 manifests,
and ``token_estimate`` uses the conservative chars/4 estimate (context.py).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from byline.generate.context import CONDITION_SECTIONS, ContextSection, estimate_tokens

#: Addenda per condition, appended after the base in listed order. Cumulative,
#: mirroring CONDITION_SECTIONS: each condition adds exactly the layer the
#: ablation ladder attributes (B style / C cognitive / D narrative).
CONDITION_ADDENDA: dict[str, tuple[str, ...]] = {
    "A": (),
    "B": ("condition_b.md",),
    "C": ("condition_b.md", "condition_c.md"),
    "D": ("condition_b.md", "condition_c.md", "condition_d.md"),
}

#: Fixed closing instruction of every user message — identical across
#: conditions, so the prefix property covers the whole ladder.
TASK_INSTRUCTION = (
    "Write the article now. Every fact, name, and verbatim quote must come from "
    "the `target_interview` section; all other sections are craft references. "
    "Begin with the title line."
)


class PromptError(RuntimeError):
    """Prompt assembly refused (unknown condition, section/condition mismatch, missing file)."""


@dataclass(frozen=True)
class PromptBundle:
    """Assembled generation prompt for one (pair, condition).

    ``messages`` is ready for ``chat_text`` (system + user). ``section_names``
    records exactly which context sections the user message contains, in order
    (evaluation/manifests read this instead of re-parsing).
    """

    condition: str
    system: str
    user: str
    messages: list[dict[str, str]]
    section_names: tuple[str, ...]
    token_estimate: int
    prompt_sha256: str


def _render_section(sec: ContextSection) -> str:
    return f"## section: {sec.name}\n{sec.purpose}\n\n{sec.content}"


def _load_addenda(condition: str, prompts_dir: Path) -> list[str]:
    parts: list[str] = []
    for name in (*("base.md",), *CONDITION_ADDENDA[condition]):
        path = prompts_dir / name
        if not path.exists():
            raise PromptError(f"prompt file not found: {path}")
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise PromptError(f"prompt file is empty: {path}")
        parts.append(text)
    return parts


def build_prompt(
    sections: Sequence[ContextSection],
    condition: str,
    *,
    prompts_dir: Path = Path("prompts"),
) -> PromptBundle:
    """Assemble the prompt for ``sections`` under ``condition`` ("A"–"D").

    ``sections`` must be exactly the condition's ``CONDITION_SECTIONS`` list
    (same names, same order) — a mismatch means the caller assembled contexts
    for a different rung of the ladder, which would silently break attribution.
    """
    if condition not in CONDITION_ADDENDA:
        raise PromptError(
            f"unknown condition {condition!r} — expected one of {sorted(CONDITION_ADDENDA)}"
        )
    expected = list(CONDITION_SECTIONS[condition])
    got = [s.name for s in sections]
    if got != expected:
        raise PromptError(
            f"condition {condition} expects sections {expected} but got {got} — "
            "pass the sections from assemble_contexts(pair)[condition] unchanged"
        )
    if not sections:
        raise PromptError(f"condition {condition} has no sections")

    system = "\n\n".join(_load_addenda(condition, prompts_dir))
    user_blocks = [_render_section(s) for s in sections] + [TASK_INSTRUCTION]
    user = "\n\n".join(user_blocks)
    payload = f"{system}\n\n{user}"
    return PromptBundle(
        condition=condition,
        system=system,
        user=user,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        section_names=tuple(expected),
        token_estimate=estimate_tokens(system) + estimate_tokens(user),
        prompt_sha256=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    )
