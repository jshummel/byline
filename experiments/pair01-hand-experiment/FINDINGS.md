# Pair-01 Hand Experiment (SPEC §16) — Findings

Date: 2026-12-05 · Done entirely by hand, no pipeline code, no LLM.
Inputs: `corpus/arts-and-culture-feature-pairs/01-interview-kimbell holy sepulcher notes.txt` (72 lines),
`01-article-a+c_kimbell holy sepulcher.txt` (20 lines, 817 words).

## 1. Format classification

**`notes`** — but *hybrid* notes, confirming SPEC §1.1 heterogeneity:

| Lines | Content type |
|---|---|
| 1–4 | Header (interviewee, date, exhibition, run dates) |
| 5–9 | **Pasted press/boilerplate text** (near-duplicate paragraphs, L5 ⊂ L6) |
| 11–13 | Interviewer question prompts ("What can visitors expect, esp if they visited Myth?") |
| 14–72 | Author shorthand fragments (the actual editorial material) |

Implication: segmentation for notes format must (a) strip/flag embedded press copy and (b) not treat
question-prompt lines as author observations.

## 2. Excerpt → passage alignment (key rows)

Full machine-readable version: `alignment_001.jsonl`. Passages = article paragraphs
(`pass_001` = title, `pass_002..019` = paragraphs, byline excluded).

| Excerpt (notes line) | Article passage | Match quality |
|---|---|---|
| L15 "Sending this stuff as an act of faith … Paris Lisbon, Messina … other end of mediterranean" | L8 (quote: "…as an act of faith to the other end of the Mediterranean…") | near-verbatim |
| L16 "Feeling of almost being a pilgrim through the act of this donation" | L8 "The act of donation was their pilgrimage." | paraphrase |
| L17 "We are secular, but we have to recognize the power of that faith…" | L9 "Though Shackelford points out that the Kimbell is secular…" | near-verbatim |
| L18 "It's really about acts of faith" | theme of L8/L10; not quoted directly | thematic |
| **L19 "A prayer in gold"** | **L1 title + L10 quote "…to them it was a prayer in gold."** | **verbatim** |
| L20 "dazzling quality … kitschy to a modernist taste" | L10 verbatim | verbatim |
| L21 "We have to back up and put ourselves in the mindset…" | L10 verbatim | verbatim |
| L33 "1580s earliest piece … to 1760s latest" | L9 "spans the 1580s to the 1760s"; L17 "just shy of 200 years" | verbatim/derived |
| L39–41 Louis XIV silver melted; 8-ft candelabras, hall of mirrors | L6 quote + L2 author's opulence framing | near-verbatim |
| L11 "Myth and this: very rare…" | L11 Myth-and-Marble "whiplash" paragraph | thematic |
| L66 liturgy/ceremony passage | L15 near-verbatim | near-verbatim |
| L71 "used for the purposed which they were originally made" | L15 verbatim | verbatim |
| L57–58 static photos / light catches | L17 final quote | near-verbatim |

**Key result:** 7+ verbatim/near-verbatim phrase carries from notes → article. The notes-as-input
strategy is validated, and for the notes format a deterministic string aligner can likely resolve
most alignments before any LLM is needed.

## 3. Thought chain (`thought_chain_001.json`)

One chain built per SPEC §4.2 schema: operation `theme_extraction`,
central theme "faith made material — opulence as an act of devotion", with `title_link`.
Every element carries its own tier (no silent merging, §3.5). Overall confidence 0.95.

## 4. `title_link` verification

✅ **Confirmed.** Note L19 contains the literal phrase "A prayer in gold"; the article title is
"A Prayer in Gold: Holy treasures make the pilgrimage…" and Shackelford's quote (article L10)
reuses it. This is a high-value `author_documented` editorial move exactly as §4.2 anticipated.

## 5. Other verified facts

- Byline "LINDSEY WILSON" present (article L20) → `author_confirmed: true` for pair 01.
- Interviewee name inconsistent **within the notes**: header L1 "George Shackleford" vs L9
  "George Shackelford"; article consistently uses "Shackelford". (Data-quality issue per §1.2.)
- Article word count 817 (Appendix A example says 812 — recount when manifest is built).

## 6. Schema validation verdict + gaps found

The §4.2 schema accommodated everything in this pair without breaking. Gaps to fix before Phase 2:

1. **Evidence needs offsets.** Add line/char offsets to evidence items; line numbers are the
   natural excerpt unit for notes format.
2. **Notes sub-types.** Add a `notes_sections` concept (header / press boilerplate / question
   prompts / author shorthand) — tier semantics differ for boilerplate vs author's own words.
3. **Speaker ambiguity.** Notes entangle author framing with near-verbatim interviewee quotes
   (e.g., L16 vs L15). Both are `author_documented` per §3.5, but a `speaker: author|interviewee|
   unknown` field would improve retrieval and interpretation.
4. **`narrative_structure` has no tier field.** Here it's my inference
   (`observation → evidence → interpretation → conclusion`, model_inferred). Add a tier or a
   chain-level "min tier" rule.
5. **Alignment tier vs content tier.** "A prayer in gold" is author_documented content, but the
   excerpt→passage *alignment* is a separate assertion with its own confidence; the schema only
   tiers elements, not alignments.

## Conclusion

SPEC §16 objectives all met: format classified, excerpts aligned, one provenance-tiered thought
chain built, `title_link` confirmed. The design (schema, provenance tiering, notes-as-input) is
validated against the highest-signal pair in the corpus. Recommended next: fold gaps 1–5 into
§4.2 before Phase 0/2 work (schema change → ask user first per boundaries), then Phase 0 manifest.