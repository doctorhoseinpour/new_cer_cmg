#!/usr/bin/env python3
"""
CER adapter for the FIDEX-CER arms (additive; mirrors the diff-specific bits of fidex_runner,
swapping raw-diff scaffolding for CER scaffolding while keeping FIDEX's neutral framing identical).

Single-variable discipline:
  - the system persona is FIDEX's, verbatim (imported FIDEX_BASE_MESSAGES);
  - the FINAL question + cautions are FIDEX's explain_diff turn, verbatim (FINAL_QUESTION);
  - only the representation-specific slots change: a "how to read CER" tutorial replaces the
    "how to read a git diff" tutorial, the CER replaces the raw diff, and a deterministic
    cer_narrator() replaces DiffNarrator as the pre-parse turn.

CER shape consumed here (produced by omega381_build_cer.py):
  {"sha": ..., "files": [{"path": "<file>", "events": [ <event>, ... ]}, ...]}
A bare {"events": [...]} (single file, no path) is also accepted.
Each event (from CER/Scripts/CER_generator.py): {op, node, level, old?, new?, enclosing{class,
function,statement}, anchor, group_id?}.
"""
import json

from fidex_runner import FIDEX_BASE_MESSAGES  # read-only reuse: FIDEX's "senior Java developer" system msg

# ---- tutorial: analog of fidex_runner.diff_reading_instruction (teach the representation) ----
CER_READING_INSTRUCTION = """A Change Event Representation (CER) lists the changes between the old and new versions of each changed Java file as a JSON list of atomic change events. Each event describes one change:
- "op": the operation - "insert" (code added), "delete" (code removed), or "replace" (code changed from "old" to "new").
- "node": the kind of code element changed (e.g., function, return_expr, if_stmt, call, operator, parameter, name, decl_stmt).
- "level": the granularity of the change (token, expr, stmt, decl, function, type).
- "old"/"new": the previous and updated code. "replace" has both; "delete" has only "old"; "insert" has only "new".
- "enclosing": where the change occurs - the containing class, function, and statement.
- "anchor": the syntactic path to the change location in the file.
- "group_id" (optional): links related events that are part of one logical change (for example, a method rename and the updates to its call sites share a group_id).

Hint: a "replace" event captures code that changed in place; "insert"/"delete" capture code that was added or removed.
"""

# ---- FINAL question + cautions: copied VERBATIM from fidex_runner.explain_diff's last user turn.
# Kept byte-identical (incl. "order of lines") so the explanation ask is the same across arms. ----
FINAL_QUESTION = (
    "Thank you! So, what are the differences between the old and new versions of each changed file?\n\n"
    "- Be careful about the different statement types, e.g., Javadoc, method call, variable declaration, etc.\n"
    "- Be mindful about the order of lines in the diff.\n"
    "- Be careful about any indentations or code style/formatting changes."
)


def _files(cer):
    """Normalize a commit CER to a list of (path, events)."""
    if isinstance(cer, dict) and "files" in cer:
        return [(f.get("path", ""), f.get("events", []) or []) for f in cer["files"]]
    if isinstance(cer, dict) and "events" in cer:
        return [(cer.get("file", {}).get("path_new", "") if isinstance(cer.get("file"), dict) else "", cer["events"])]
    if isinstance(cer, list):  # list of per-file CER dicts
        out = []
        for d in cer:
            out.append((d.get("file", {}).get("path_new", "") or d.get("path", ""), d.get("events", []) or []))
        return out
    return []


def _loc(ev):
    enc = ev.get("enclosing") or {}
    if enc.get("function"):
        return f"function {enc['function']}"
    if enc.get("class"):
        return f"class {enc['class']}"
    return "the file"


def cer_narrator(cer):
    """Deterministic linearization of CER events -- analog of fidex_runner.DiffNarrator.
    Continuous numbering across files within the commit. No LLM."""
    files = _files(cer)
    out = []
    i = 1
    for path, events in files:
        hdr = f"File {path} has been modified in this commit." if path else "The following file has been modified in this commit."
        out.append(f"{hdr}\n\nFollowing changes have been made to the file:\n")
        if not events:
            out.append("(no atomic change events extracted for this file)\n")
        for ev in events:
            node = ev.get("node", "code")
            loc = _loc(ev)
            op = ev.get("op")
            old = (ev.get("old") or "").strip()
            new = (ev.get("new") or "").strip()
            if op == "replace":
                out.append(f"{i}. In {loc}, the {node} was replaced:\n```\n{old}\n```\nwith:\n```\n{new}\n```\n")
            elif op == "insert":
                out.append(f"{i}. In {loc}, a {node} was inserted:\n```\n{new}\n```\n")
            elif op == "delete":
                out.append(f"{i}. In {loc}, the {node} was removed:\n```\n{old}\n```\n")
            else:
                out.append(f"{i}. In {loc}, the {node} was changed.\n")
            i += 1
        out.append("")
    return "\n".join(out).strip()


def render_cer(cer):
    """Compact CER text for the final-prompt change-slot (the canonical CER form: JSON)."""
    files = _files(cer)
    payload = [{"file": p, "events": evs} for p, evs in files]
    return json.dumps(payload, indent=2, ensure_ascii=True)


def explain_from_cer(client, model, cer, max_tokens=1000):
    """CER-grounded FIDEX explanation. Same scripted shape + decoding as fidex_runner.explain_diff;
    only the representation-specific turns differ (CER tutorial / CER / cer_narrator). Returns prose."""
    cer_text = render_cer(cer)
    messages = FIDEX_BASE_MESSAGES + [
        {"role": "user", "content": "How can I read a Change Event Representation (CER)?"},
        {"role": "assistant", "content": CER_READING_INSTRUCTION},
        {"role": "user", "content": f"Follow the instructed steps for the following CER:\n\n{cer_text}"},
        {"role": "assistant", "content": cer_narrator(cer)},
        {"role": "user", "content": FINAL_QUESTION},
    ]
    resp = client.chat.completions.create(
        model=model, messages=messages, temperature=0, max_tokens=max_tokens
    )
    return resp.choices[0].message.content
