# Attribution

This repository builds on prior work. Credit and provenance:

## CER (Change Event Representation) — `CER/`
The `CER/` directory is **vendored** from our colleagues' Change Event Representation tool (srcDiff-XML →
JSON change events). Its inner `.git` history was stripped when vendoring so it can be edited freely here;
the upstream project remains the canonical source. The richer-CER work centers on
`CER/Scripts/CER_generator.py`. Please preserve any license/notices that ship inside `CER/` and credit the
original authors in derived work.

## OMEGA / FIDEX — vendored prompts & logic
The FIDEX pipeline in `analysis/fidex/fidex_runner.py` **vendors verbatim** the prompt scaffolding and
diff-narration logic from the OMEGA project (commit-message generation): `DiffNarrator`,
`diff_reading_instruction`, `FIDEX_BASE_MESSAGES`, `explain_diff`, `ANSWERING_INSTRUCTIONS`, `SYSTEM_MSG`,
`USER_PROMPT_TMPL`, and `format_output`. Inline comments in that file cite the exact OMEGA source
locations. The original OMEGA repository is **not** included (not needed at runtime); cite it in any
publication.

## Datasets
- **OMEGA-381**: the small Java commit benchmark used by the OMEGA/FIDEX work (context derived from
  OMEGA's published `FIDEX.csv`).
- **AIDev-366**: a curated 366-commit subset (`data/aidev/build/curated_benchmark.jsonl`) drawn from the
  AIDev dataset (Hugging Face); see `docs/findings/03-aidev-analysis.md` for provenance.

Pre-computed method/class summaries (`analysis/context/out/summaries_*.jsonl`) were generated with
Llama-3.1-8B following the OMEGA CMMS / class-summary procedures.
