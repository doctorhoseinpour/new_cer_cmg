#!/usr/bin/env python3
"""
Faithful FIDEX / OMEGA candidate-B generator for our AIDev benchmark.

WHAT THIS IS
------------
A thin, dependency-light re-implementation of OMEGA's "in-context + FIDEX" commit-message
generation path, run against our 366-commit benchmark to produce *candidate B* (the SLM message).

It reproduces the ORIGINAL pipeline's outputs by reusing the original PROMPT STRINGS and the
Diff Narrator algorithm VERBATIM (those are what determine the model's output). The only thing
replaced is OMEGA's rotted langchain plumbing -> a plain OpenAI-compatible client pointed at a
local vLLM server. This substitution is output-immaterial and is logged in
docs/findings/05-repro-fidelity.md (deviation #1).

FIDELITY MAP (source of truth = the cloned OMEGA repo under omega/)
- Final generation prompt  : omega/CMG/agent_chains/incontext.py   (is_instruction_tuned branch,
                             the post-survey "Modified" answering_instructions -- the active/
                             uncommented one used for RQ3/FIDEX). Reproduced verbatim below.
- FIDEX diff explanation    : omega/common/fidex.py::explain_diff  (+ diff_reading_instruction).
                             Reproduced verbatim below.
- Diff Narrator             : omega/common/diff_narrator.py::DiffNarrator. Vendored verbatim below
                             (only the .debug logger swapped for a no-op; logging never affects output).
- get_git_diff (use_fidex)  : omega/CMG/Agent_tools.py::get_git_diff_from_commit_url ->
                             "\n" + diff + "\n\n" + explain_diff(diff). Reproduced.
- PR / issue formatting      : omega/CMG/crawl_pr_issue.py::get_pr_content / get_github_issue_content.
                             Reproduced verbatim; fed from OUR stored records (deviation #3) instead
                             of a live GitHub crawl (same source data, reproducible).
- format_output             : omega/CMG/utils.py::format_output. Vendored verbatim below.

BLOCKED CONTEXT FIELDS (deviation #2): changed_method_summaries (CMMS), class functionality
summary, and changed-files importance require dead-figshare assets / licensed SciTools Understand.
For the pilot they are filled with the pipeline's OWN documented no-op fallback strings (the real
states the original emits when changes aren't in a method/class body or only one file changed).

MODEL: casperhansen/llama-3-8b-instruct-awq (the paper's RQ3 SLM), served by vLLM, temperature 0.
Per-call caps: FIDEX explanation max_tokens=1000; final generation max_tokens=500.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

from openai import BadRequestError, OpenAI

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/aidev/build/curated_benchmark.jsonl"
OMEGA_381 = ROOT / "omega/cmg_results/llama-3-8b-instruct-awq/FIDEX.csv"
OUT_DIR = Path(__file__).resolve().parent / "out"

# ----------------------------------------------------------------------------------------------
# VENDORED VERBATIM from omega/common/diff_narrator.py (logger calls -> no-op; output-identical).
# ----------------------------------------------------------------------------------------------
from typing import Dict, List


class DiffNarrator:
    """Verbatim copy of omega/common/diff_narrator.py::DiffNarrator (show_line_types kept)."""

    def __init__(self, show_line_types):
        self.show_line_types = show_line_types

    def get_narrative(self, diff):
        self.diff = diff
        self._descriptions = ""
        self._parse_diff()
        return self._descriptions

    def _add_description(self, description: str):
        self._descriptions += description.lstrip()

    def _parse_hunk_header(self, header: str) -> Dict[str, int]:
        match = re.match(r"@@ -(\d+),?(\d*) \+(\d+),?(\d*) @@", header)
        if match:
            old_start = int(match.group(1))
            old_length = int(match.group(2)) if match.group(2) else 1
            new_start = int(match.group(3))
            new_length = int(match.group(4)) if match.group(4) else 1
            return {
                "old_start": old_start,
                "old_length": old_length,
                "new_start": new_start,
                "new_length": new_length,
            }
        else:
            return {"old_start": 0, "old_length": 0, "new_start": 0, "new_length": 0}

    def _parse_diff_header(self, line: str) -> str:
        match = re.match(r"diff --git \"?a/([^\"]+)\"? \"?b/([^\"]+)\"?", line)
        if match:
            return match.group(1), match.group(2)
        else:
            return "unknown_file"

    def _get_line_type(self, line):
        line = line.strip()
        if line.startswith("//"):
            return "comment"
        elif line.startswith("/*") or line.endswith("*/") or line.startswith("*"):
            return "Javadoc"
        else:
            return "code"

    def _get_lines_type(self, lines: List[str]):
        if not self.show_line_types:
            return ""
        first_line = lines[0]
        last_line = lines[-1]
        first_line_type = self._get_line_type(first_line)
        last_line_type = self._get_line_type(last_line)
        if first_line_type == last_line_type:
            return first_line_type
        else:
            return ""

    def _add_replaced_lines_description(self, removed_lines, added_lines):
        old_lines = [l for _, l in removed_lines]
        new_lines = [l for _, l in added_lines]
        old_lines_type = self._get_lines_type(old_lines)
        new_lines_type = self._get_lines_type(new_lines)
        new_lines_str = "\n".join(new_lines)
        old_lines_str = "\n".join(old_lines)
        desc = f"{self._change_num}.\nFollowing {old_lines_type} line(s)\n```\n{old_lines_str}\n```\nis replaced with with following {new_lines_type} line(s)\n```\n{new_lines_str}\n```\n\n"
        self._add_description(desc)
        self._change_num += 1

    def _indentify_replaced_lines(self, removed_lines, added_lines):
        if removed_lines and added_lines and removed_lines[0][0] == added_lines[0][0]:
            self._add_replaced_lines_description(removed_lines, added_lines)
            return True
        return False

    def _parse_diff(self):
        current_file = None
        current_hunk = None
        self._change_num = 1
        lines = self.diff.splitlines()
        i = 0
        removed_lines = []
        added_lines = []
        while i < len(lines):
            line = lines[i]
            if line.startswith("diff --git"):
                current_file, new_name = self._parse_diff_header(line)
                self._add_description(
                    f"File {current_file} has been modified in this commit. "
                )
                if new_name != current_file:
                    self._add_description(f"It has been renamed to {new_name}.")
                self._add_description(
                    "\n\nFollowing changes have been made to the file:\n\n"
                )
                i += 1
                continue
            if line.startswith("@@"):
                current_hunk = self._parse_hunk_header(line)
                old_lines_to_process = current_hunk["old_length"]
                new_lines_to_process = current_hunk["new_length"]
                last_edit = None
                removed_lines = []
                added_lines = []
                i += 1
                continue
            if current_file and current_hunk:
                if line.startswith("+") and not line.startswith("+++"):
                    if last_edit == "-" and added_lines:
                        self._add_replaced_lines_description(removed_lines, added_lines)
                        removed_lines = []
                        added_lines = []
                    current_line_number = (
                        current_hunk["new_start"]
                        + current_hunk["new_length"]
                        - new_lines_to_process
                    )
                    added_lines.append((current_line_number, line[1:]))
                    last_edit = "+"
                    new_lines_to_process -= 1
                elif line.startswith("-") and not line.startswith("---"):
                    if last_edit == "+" and added_lines:
                        self._add_replaced_lines_description(removed_lines, added_lines)
                        removed_lines = []
                        added_lines = []
                    current_line_number = (
                        current_hunk["old_start"]
                        + current_hunk["old_length"]
                        - old_lines_to_process
                    )
                    removed_lines.append((current_line_number, line[1:]))
                    last_edit = "-"
                    old_lines_to_process -= 1
                elif not line.startswith("+") and not line.startswith("-"):
                    if added_lines and removed_lines:
                        self._add_replaced_lines_description(removed_lines, added_lines)
                        removed_lines = []
                        added_lines = []
                    elif removed_lines:
                        old_lines = [l for _, l in removed_lines]
                        old_lines_type = self._get_lines_type(old_lines)
                        old_lines_str = "\n".join(old_lines)
                        self._add_description(
                            f"{self._change_num}. Following {old_lines_type} line(s) are removed:\n\n```\n{old_lines_str}\n```\n\n"
                        )
                        self._change_num += 1
                        removed_lines = []
                    elif added_lines:
                        new_lines = [l for _, l in added_lines]
                        new_lines_type = self._get_lines_type(new_lines)
                        plural = "s" if len(added_lines) > 1 else ""
                        new_lines_str = "\n".join(new_lines)
                        self._add_description(
                            f"{self._change_num}. Following {new_lines_type} line{plural} are inserted after line {added_lines[0][0]}:\n\n```\n{new_lines_str}\n```\n\n"
                        )
                        self._change_num += 1
                        added_lines = []
                    old_lines_to_process -= 1
                    new_lines_to_process -= 1
            i += 1

        if added_lines and removed_lines:
            self._add_replaced_lines_description(removed_lines, added_lines)
            removed_lines = []
            added_lines = []
        elif removed_lines:
            old_lines = [l for _, l in removed_lines]
            old_lines_type = self._get_lines_type(old_lines)
            old_lines_str = "\n".join(old_lines)
            self._add_description(
                f"{self._change_num}. Following {old_lines_type} line(s) are removed:\n\n```\n{old_lines_str}\n```\n\n"
            )
            self._change_num += 1
            removed_lines = []
        elif added_lines:
            new_lines = [l for _, l in added_lines]
            new_lines_type = self._get_lines_type(new_lines)
            plural = "s" if len(added_lines) > 1 else ""
            new_lines_str = "\n".join(new_lines)
            self._add_description(
                f"{self._change_num}. Following {new_lines_type} line{plural} are inserted after line {added_lines[0][0]}:\n\n```\n{new_lines_str}\n```"
            )
            added_lines = []


narrator = DiffNarrator(False)  # matches `narrator = DiffNarrator(False)` in diff_narrator.py

# ----------------------------------------------------------------------------------------------
# VENDORED VERBATIM from omega/common/fidex.py  (diff_reading_instruction + explain_diff messages)
# is_instruction_tuned = True (llama-3-8b-instruct is instruction-tuned), so base_messages = system.
# ----------------------------------------------------------------------------------------------
diff_reading_instruction = """A git diff lists modified/added/deleted Java files information in the following format:
`--- a/file.java\\n+++ b/file.java`: indicates the files being compared, with `a/` representing the name of the modified file before the commit and `b/` the name of the modified file after the commit.
The changes to the file are then shown as a list of hunks, where each hunk consists of:
1. A hunk header like '@@ -5,8 +5,9 @@' that states that the hunk covers the lines 5 to 13 (5+8) before the commit and lines 5 to 14 (5+9) after the commit.
2. In each hunk, changed lines are listed with:
    The prefix '+': for added lines
    The prefix '-': for deleted lines
3. Unchanged lines are listed with no prefix and are present in both the old and new versions.

Hint: Replaced lines can be seen as a sequence of deleted lines followed by a sequence added lines.
"""

FIDEX_BASE_MESSAGES = [
    {
        "role": "system",
        "content": "You are a senior Java developer. Answer my questions factually and precisely.",
    }
]


def _role(role):
    # OMEGA tuples used ("system"|"human"|"ai"); map to OpenAI chat roles.
    return {"human": "user", "ai": "assistant", "system": "system"}[role]


def explain_diff(client, model, diff):
    """Verbatim message list from omega/common/fidex.py::explain_diff (instruction-tuned branch)."""
    messages = FIDEX_BASE_MESSAGES + [
        {"role": "user", "content": "How can I read a git diff?"},
        {"role": "assistant", "content": diff_reading_instruction},
        {"role": "user", "content": f"Follow the instructed steps for the following diff:\n\n{diff}"},
        {"role": "assistant", "content": narrator.get_narrative(diff)},
        {
            "role": "user",
            "content": (
                "Thank you! So, what are the differences between the old and new versions of each changed file?\n\n"
                "- Be careful about the different statement types, e.g., Javadoc, method call, variable declaration, etc.\n"
                "- Be mindful about the order of lines in the diff.\n"
                "- Be careful about any indentations or code style/formatting changes."
            ),
        },
    ]
    resp = client.chat.completions.create(
        model=model, messages=messages, temperature=0, max_tokens=1000
    )
    return resp.choices[0].message.content


# ----------------------------------------------------------------------------------------------
# VENDORED VERBATIM from omega/CMG/agent_chains/incontext.py (is_instruction_tuned branch,
# active "Modified - Used After Survey" answering_instructions).
# ----------------------------------------------------------------------------------------------
ANSWERING_INSTRUCTIONS = """ANSWERING FORMAT AND INSTRUCTIONS
Your commit message must be in the following format:

```json
{
    "type": "the type of the commit",
    "subject": "the subject of the commit message",
    "body": "the body of the commit message"
}
```

- The subject must be at most 72 characters. It should contain a brief summary of the changes introduced by the commit. You must use **imperative mood** to write the subject in the present tense. Do not repeat the type in the subject.
- The body is optional but strongly recommended. It should comprehensively provide additional relevant contextual information about **all** the changes made and/or justifications/motivations behind them. It must be written as detailed as possible. If you do not provide a body, you should use an empty string for its value. You are strongly encouraged to provide a body based on all the provided context.
- Body should not include code blocks or snippets.
- Do not write generic/uniformative/useless sentences in body. Provide only important and relevant information.
- The type is the software maintenance activity type of the commit that should be determined based on the commit changes, commit message body and subject. The type must be exactly one of the following: feat, fix, style, refactor.  No other values are acceptable. The definitions of these activities are given below:
feat: introducing NEW features into the system. (feat is short for feature)
fix: FIXING faults or software bugs.
style: code FORMAT changes such as fixing redundant white-space, adding missing semi-colons, and similar changes.
refactor: changes made to the INTERNAL STRUCTURE of software to make it easier to understand and cheaper to modify without changing its observable behavior.
- Type should not be repeated in the subject. Remember, type should be determined based on the commit changes, commit message body and subject.
"""

SYSTEM_MSG = (
    "You are an AI model that specializes in generating high quality commit messages. "
    "You will be given contextual information about a commit, and your task is to generate a commit message of high quality for it.\n\n"
    f"{ANSWERING_INSTRUCTIONS}"
)

USER_PROMPT_TMPL = (
    "START OF COMMIT CONTEXT\n\n"
    "The Git diff:\n{git_diff}\n\n"
    "Changed files relative importance:\n{changed_files_importance}\n\n"
    "This is the changed method(s) summaries:\n{changed_method_summaries}\n\n"
    "Here is the changed class(es) functionality summary:\n{changed_class_functionality_summary}\n\n"
    "Here is the associated issue(s):\n{associated_issues}\n\n"
    "Here is the associated pull request(s):\n{associated_pull_requests}\n\n"
    "END OF COMMIT CONTEXT\n\nYour commit message: "
)

# ----------------------------------------------------------------------------------------------
# Documented no-op fallback strings (verbatim from the OMEGA tools) for the BLOCKED context fields.
# ----------------------------------------------------------------------------------------------
FALLBACK_METHOD_SUMMARIES = (
    "The code changes in this git diff are not located within any method body."
)
FALLBACK_CLASS_SUMMARY = (
    "The code changes in this git diff are not located within any class body. "
    "They might be either import statement or comment changes."
)
FALLBACK_IMPORTANCE_SINGLE = (
    "There is only one changed file in this commit. There was no need to use this tool."
)
FALLBACK_IMPORTANCE_MULTI = "Could not figure out the most important file(s)."
NO_ISSUE = "There is no issue report associated with this commit url (git diff)"
NO_PR = "There is no pull request associated with this commit url (git diff)"

# ----------------------------------------------------------------------------------------------
# VENDORED VERBATIM from omega/CMG/utils.py::format_output and crawl_pr_issue._get_content_before_hr
# ----------------------------------------------------------------------------------------------
try:
    import json_repair  # optional; only used in the last fallback branch
except Exception:
    json_repair = None


def _get_content_before_hr(content):
    match = re.search(r"^(.*?)(?=\n-{4,})", content, re.DOTALL)
    if match:
        return match.group(1)
    return content


def format_output(raw_output):
    if isinstance(raw_output, dict):
        try:
            subject = (
                re.search(r"(.*?:\s*)?(.*)", raw_output["subject"], re.DOTALL)
                .group(2)
                .replace("\\", "")
            )
            body = raw_output.get("body", "")
            if body:
                body = re.search(r"(.*?:\s*)?(.*)", body, re.DOTALL).group(2).replace("\\", "")
            return f"{raw_output['type']}: {subject}\n{body}".strip()
        except KeyError:
            return str(raw_output)

    matches = re.search(
        r'({[\s\n]*(\s*".+"\s*:\s*".*"[,\s\n]*)+[\s\n]*})', raw_output, re.DOTALL
    )
    if matches:
        json_str = matches[0]
        m = re.match(
            r'{\s*"type"\s*:\s*"(.*)",\s*"subject":\s*"(.*?)"(,\s*"body"\s*:\s*"(.*?)")?,?\s*}',
            json_str,
            re.DOTALL,
        )
        try:
            cm_type = m.group(1)
            subject = re.match(r"(.*?:\s*)?(.*)", m.group(2)).group(0).replace("\\", "")
            body = re.sub(r"\\[^n]", "", m.group(4)) if m.group(4) else ""
            return f"{cm_type}: {subject}\n{body}".strip()
        except Exception:
            return raw_output
    else:
        try:
            if json_repair is not None:
                json_output = json_repair.loads(raw_output)
            else:
                json_output = json.loads(raw_output)
            if isinstance(json_output, list):
                json_output = json_output[0]
            return f"{json_output['type']}: {json_output['subject']}\n{json_output.get('body', '')}"
        except Exception:
            m = re.search(
                r"Type\s*:(.*)Subject\s*:(.*)Body\s*:(.*)",
                raw_output,
                flags=re.DOTALL | re.IGNORECASE,
            )
            if m:
                return f"{m.group(1).strip()}: {m.group(2).strip()}\n{m.group(3).strip()}"
            return raw_output


# ----------------------------------------------------------------------------------------------
# Context assembly from OUR records (mirrors the OMEGA tools' output strings).
# ----------------------------------------------------------------------------------------------
def _s(v):
    """Coerce a possibly-missing/NaN field to a clean string."""
    if v is None or isinstance(v, float):  # float covers JSON null read back as NaN
        return ""
    return str(v)


def build_pr_text(rec):
    title = _s(rec.get("pr_title"))
    body = _s(rec.get("pr_body"))
    if not title and not body:
        return NO_PR
    body = _get_content_before_hr(body)
    return f"Title: {title}\nBody: {body}".strip()


# ---- STRICT temporal gate: drop the PR when the commit PREDATES the PR (the PR body is post-hoc,
# it did not exist when the commit was authored). Applied to BOTH pipelines. Issues are NOT gated
# (they predate the commit). Logged as deviation in docs/findings/05-repro-fidelity.md.
_PR_TIMING = None


def _pr_timing():
    global _PR_TIMING
    if _PR_TIMING is None:
        import csv as _csv
        from datetime import datetime
        _PR_TIMING = {}
        path = ROOT / "analysis/out/pr_commit_timing.csv"
        if path.exists():
            def parse(s):
                if not s:
                    return None
                try:
                    return datetime.fromisoformat(s.replace("Z", "+00:00"))
                except ValueError:
                    return None
            for r in _csv.DictReader(open(path)):
                _PR_TIMING[r["sha"]] = (parse(r.get("commit_committer_date")), parse(r.get("pr_created_at")))
    return _PR_TIMING


def pr_predates(sha):
    """True if the commit was authored BEFORE its PR was opened -> the PR is post-hoc -> drop it."""
    t = _pr_timing().get(sha)
    if not t or t[0] is None or t[1] is None:
        return False  # no timing -> keep (conservative)
    return t[0] < t[1]


def build_pr_text_gated(rec):
    return NO_PR if pr_predates(rec.get("sha", "")) else build_pr_text(rec)


def build_issue_text(rec):
    issues = rec.get("linked_issues") or []
    if not issues:
        return NO_ISSUE
    content = []
    for iss in issues:
        content.append(f"Issue ID: {iss.get('number')}")
        content.append(f"Title: {_s(iss.get('title'))}")
        content.append(f"Body: {(_get_content_before_hr(_s(iss.get('body')))).strip()}")
        content.append("\n")
    return "\n".join(content).strip()


def build_importance(rec):
    n_files = rec.get("n_files")
    if n_files is not None and int(n_files) <= 1:
        return FALLBACK_IMPORTANCE_SINGLE
    return FALLBACK_IMPORTANCE_MULTI


# ----------------------------------------------------------------------------------------------
# Precomputed CMMS (changed-method summaries) and class-functionality summaries, generated this
# session by gen_summaries.py / gen_class_summaries.py (Llama-3.1-8B, faithful 5-aspect CMMS +
# zero-shot class summaries; doc-stripped for the OMEGA/B side). Keyed by sha; full 366 coverage.
# These REPLACE the deviation-#2 no-op fallback strings: when a sha is present we feed the real
# summary, else we fall back to the documented no-op (so prompt shape is always valid).
# ----------------------------------------------------------------------------------------------
CMMS_PATH = ROOT / "analysis/context/out/summaries_cmms.jsonl"
CLASS_OMEGA_PATH = ROOT / "analysis/context/out/summaries_class_omega.jsonl"
_CMMS = None
_CLASS = None


def _load_jsonl_by_sha(path, value_key):
    out = {}
    if path.exists():
        for line in open(path):
            r = json.loads(line)
            v = r.get(value_key)
            if v and str(v).strip():
                out[r["sha"]] = str(v)
    return out


def cmms_for(sha):
    global _CMMS
    if _CMMS is None:
        _CMMS = _load_jsonl_by_sha(CMMS_PATH, "changed_method_summaries")
    return _CMMS.get(sha, FALLBACK_METHOD_SUMMARIES)


def class_summary_for(sha):
    global _CLASS
    if _CLASS is None:
        _CLASS = _load_jsonl_by_sha(CLASS_OMEGA_PATH, "changed_class_functionality_summary")
    return _CLASS.get(sha, FALLBACK_CLASS_SUMMARY)


# ----------------------------------------------------------------------------------------------
# DEVIATION #6 (opt-in): truncation strategies to fit the diff into the model's context window.
# Default is 'none' (OMEGA's faithful skip-on-overflow). 'blind' = head cut (S0 baseline).
# 'smart' = structure-aware proportional: keep all file/hunk headers, allocate a token budget
# across files proportional to their change size (per-file floor), keep whole hunks in order.
# ----------------------------------------------------------------------------------------------
_TOK = None


def _tok():
    global _TOK
    if _TOK is None:
        import glob
        from transformers import AutoTokenizer
        # Prefer explicit env, else the served model id, else any cached llama-3.x AWQ snapshot.
        path = os.getenv("SLM_TOKENIZER") or os.getenv("SLM_MODEL")
        if not path or not os.path.exists(str(path)):
            cands = []
            for pat in (
                "models--hugging-quants--Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
                "models--casperhansen--llama-3-8b-instruct-awq",
            ):
                cands += glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{pat}/snapshots/*/"))
            # if SLM_MODEL is a HF id (not a local path), let from_pretrained resolve it directly
            path = cands[0] if cands else (os.getenv("SLM_MODEL") or
                   "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4")
        _TOK = AutoTokenizer.from_pretrained(path)
    return _TOK


def _nt(s):
    return len(_tok()(s, add_special_tokens=False)["input_ids"])


def _split_files(diff):
    files, cur, hunk = [], None, None
    for ln in diff.splitlines():
        if ln.startswith("diff --git"):
            if cur:
                files.append(cur)
            cur, hunk = {"header": [ln], "hunks": []}, None
        elif cur is not None and ln.startswith("@@"):
            hunk = {"hdr": ln, "body": []}
            cur["hunks"].append(hunk)
        elif cur is not None and hunk is None:
            cur["header"].append(ln)        # index / --- / +++ / mode lines
        elif cur is not None:
            hunk["body"].append(ln)
    if cur:
        files.append(cur)
    return files


def _changed_tokens(f):
    c = 0
    for h in f["hunks"]:
        for b in h["body"]:
            if (b.startswith("+") and not b.startswith("+++")) or (b.startswith("-") and not b.startswith("---")):
                c += _nt(b)
    return c


def _truncate_hunk(h, budget):
    out, used, omitted = [h["hdr"]], _nt(h["hdr"]), 0
    for b in h["body"]:
        c = _nt(b)
        if used + c <= budget:
            out.append(b); used += c
        else:
            omitted += 1
    if omitted:
        out.append(f"... [{omitted} diff line(s) omitted] ...")
    return "\n".join(out)


def truncate_diff(diff, budget, strategy="smart"):
    """Return (new_diff, was_truncated). budget = approx diff token budget."""
    if strategy == "blind":
        ids = _tok()(diff, add_special_tokens=False)["input_ids"]
        if len(ids) <= budget:
            return diff, False
        return _tok().decode(ids[:budget]) + "\n... [diff truncated to fit context] ...", True

    files = _split_files(diff)
    if not files or _nt(diff) <= budget:
        return diff, False

    def build_file(f, fb):
        """Keep header + whole hunks (in order) up to fb tokens; truncate/drop the rest."""
        fhead = "\n".join(f["header"])
        parts, used, dropped, trunc = [fhead], _nt(fhead), 0, False
        for h in f["hunks"]:
            ht = h["hdr"] + "\n" + "\n".join(h["body"])
            hc = _nt(ht)
            if used + hc <= fb:
                parts.append(ht); used += hc
            elif used <= _nt(fhead) + 2:          # huge first hunk -> truncate it in place
                parts.append(_truncate_hunk(h, max(20, fb - used))); used = fb; trunc = True
            else:
                dropped += 1
        if dropped:
            parts.append(f"... [{dropped} more hunk(s) omitted] ..."); trunc = True
        return "\n".join(parts), trunc

    # Greedy-proportional over files, biggest-change first; drop the long tail when the budget runs out.
    order = sorted(range(len(files)), key=lambda i: -_changed_tokens(files[i]))
    weights = {i: max(1, _changed_tokens(files[i])) for i in order}
    remaining = budget
    out, omitted, truncated = {}, 0, False
    for pos, i in enumerate(order):
        f = files[i]
        hc = _nt("\n".join(f["header"]))
        if remaining < hc + 40:                   # can't fit even a header+a line -> drop this & the rest
            omitted += len(order) - pos
            break
        wrem = sum(weights[j] for j in order[pos:])
        share = int(remaining * weights[i] / wrem) if wrem else remaining
        target = max(hc + 60, share)
        ftext, ftrunc = build_file(f, target)
        out[i] = ftext
        truncated = truncated or ftrunc
        remaining -= _nt(ftext)
    if omitted:
        truncated = True
    # re-emit kept files in ORIGINAL order; append an omitted-files marker at the end
    pieces = [out[i] for i in range(len(files)) if i in out]
    if omitted:
        pieces.append(f"... [{omitted} more changed file(s) omitted to fit context] ...")
    return "\n".join(pieces), truncated


def assemble_context_from_record(client, model, rec, strategy="none", budget=None, ctx_chars=None):
    """Assemble the 6 in-context fields for one of our benchmark records (use_fidex=True path).

    strategy/budget: optional diff truncation (deviation #6). strategy in {none, blind, smart};
    when not 'none', the RAW DIFF is reduced to ~budget tokens BEFORE the pipeline runs, so the
    narrative + FIDEX explanation + final prompt all shrink with it and the scaffolding is preserved.
    """
    raw_diff = rec["diff"]
    truncated = False
    if strategy != "none" and budget:
        raw_diff, truncated = truncate_diff(raw_diff, budget, strategy)

    def cap(s):
        if ctx_chars is not None and len(s) > ctx_chars:
            return s[:ctx_chars] + " ...[truncated]"
        return s

    diff_summary = explain_diff(client, model, raw_diff)
    git_diff = "\n" + raw_diff + "\n\n" + diff_summary  # == Agent_tools use_fidex branch
    sha = rec.get("sha", "")
    return {
        "git_diff": git_diff,
        "changed_files_importance": build_importance(rec),
        "changed_method_summaries": cap(cmms_for(sha)),  # precomputed CMMS (no-op fallback if absent)
        "changed_class_functionality_summary": cap(class_summary_for(sha)),  # precomputed class summary
        "associated_issues": cap(build_issue_text(rec)),
        "associated_pull_requests": cap(build_pr_text_gated(rec)),
        "_diff_summary": diff_summary,
        "_truncated": truncated,
    }


def generate_message(client, model, context):
    user_prompt = USER_PROMPT_TMPL.format(
        git_diff=context["git_diff"],
        changed_files_importance=context["changed_files_importance"],
        changed_method_summaries=context["changed_method_summaries"],
        changed_class_functionality_summary=context["changed_class_functionality_summary"],
        associated_issues=context["associated_issues"],
        associated_pull_requests=context["associated_pull_requests"],
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        max_tokens=500,
    )
    raw = resp.choices[0].message.content
    return raw, format_output(raw)


# ----------------------------------------------------------------------------------------------
# Drivers
# ----------------------------------------------------------------------------------------------
def load_bench():
    return [json.loads(l) for l in open(BENCH)]


def stratified_sample(records, per_tier, seed=42):
    import random

    rng = random.Random(seed)
    by_tier = {}
    for r in records:
        by_tier.setdefault(r["tier"], []).append(r)
    picked = []
    for tier in sorted(by_tier):
        pool = by_tier[tier]
        rng.shuffle(pool)
        picked.extend(pool[:per_tier])
    return picked


def run_bench(client, model, args):
    records = load_bench()
    if args.shas:
        want = set(args.shas.split(","))
        sel = [r for r in records if r["sha"] in want]
    else:
        sel = stratified_sample(records, args.per_tier)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / args.out
    n = 0
    with open(out_path, "w") as fout:
        for i, r in enumerate(sel, 1):
            tag = f"{r['repo_full_name']}@{r['sha'][:8]} ({r['tier']})"
            base = {
                "sha": r["sha"],
                "repo_full_name": r["repo_full_name"],
                "tier": r["tier"],
                "churn": r["churn"],
                "candidate_A": r["commit_message"],
            }
            # strategy='none' unless --truncate (then shrink-on-overflow, deviation #6)
            strategy = args.trunc_strategy if args.trunc_strategy != "none" else ("smart" if args.truncate else "none")
            # AUTO budget = "shrink just enough" for the binding (FIDEX-explanation) call, where the
            # diff appears alongside its ~equal-size narrative: diff+narrative+instr+out <= window.
            budget = args.diff_budget_tokens or max(512, (args.ctx_window - 1000 - 400) // 2)
            ctx_chars = args.max_ctx_chars if strategy != "none" else None
            wrote = False
            while not wrote:
                try:
                    ctx = assemble_context_from_record(client, model, r, strategy, budget, ctx_chars)
                    raw, amg = generate_message(client, model, ctx)
                    rec = {
                        **base,
                        "candidate_B_raw": raw,
                        "candidate_B": amg,
                        "context_overflow": False,
                        "diff_truncated": ctx["_truncated"],
                        "trunc_strategy": strategy,
                        "diff_budget_tokens": budget if strategy != "none" else None,
                        "fidex_diff_summary": ctx["_diff_summary"],
                        "context": {k: v for k, v in ctx.items() if not k.startswith("_")},
                    }
                    fout.write(json.dumps(rec) + "\n"); fout.flush()
                    n += 1; wrote = True
                    note = f" [TRUNC b={budget}]" if ctx["_truncated"] else ""
                    print(f"[{i}/{len(sel)}] {tag} ->{note} {amg.splitlines()[0][:80] if amg else '(empty)'}")
                except BadRequestError as e:
                    msg = str((e.body or {}).get("message", "")) if getattr(e, "body", None) else str(e)
                    if "maximum context" not in msg:
                        print(f"ERROR on {r['sha'][:8]}: {e}", file=sys.stderr); break
                    if strategy != "none":
                        # shrink the diff budget and retry until the server accepts (deviation #6)
                        if budget // 2 >= 200:
                            budget //= 2
                            print(f"    overflow -> retrying {tag} with diff budget {budget} tokens")
                            continue
                    # faithful default (or cap exhausted): record the overflow as an empty message
                    rec = {**base, "candidate_B_raw": "", "candidate_B": "", "context_overflow": True}
                    fout.write(json.dumps(rec) + "\n"); fout.flush()
                    n += 1; wrote = True
                    print(f"[{i}/{len(sel)}] {tag} -> [CONTEXT OVERFLOW > {args.ctx_window} tok: no message]")
                except Exception as e:
                    print(f"ERROR on {r['sha'][:8]}: {e}", file=sys.stderr); break
    print(f"\nWrote {n} candidate-B messages -> {out_path}")


def run_omega381(client, model, args):
    """FIDEX wiring gate: feed OMEGA's OWN stored context columns (incl. their real CMMS/class/
    importance) into the final-generation prompt and compare our 8B output to their stored AMG."""
    import csv

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / args.out
    rows = []
    with open(OMEGA_381) as f:
        for row in csv.DictReader(f):
            rows.append(row)
            if len(rows) >= args.n:
                break
    with open(out_path, "w") as fout:
        for i, row in enumerate(rows, 1):
            ctx = {
                "git_diff": row["git_diff"],  # already includes their FIDEX explanation
                "changed_files_importance": row.get("changed_files_importance") or "",
                "changed_method_summaries": row.get("changed_method_summaries") or "",
                "changed_class_functionality_summary": row.get("changed_class_functionality_summary") or "",
                "associated_issues": row.get("associated_issues") or "",
                "associated_pull_requests": row.get("associated_pull_requests") or "",
            }
            raw, amg = generate_message(client, model, ctx)
            rec = {
                "commit_url": row["commit_url"],
                "their_AMG": row["AMG"],
                "our_AMG_raw": raw,
                "our_AMG": amg,
                "HM": row.get("HM"),
                "OMG": row.get("OMG"),
            }
            fout.write(json.dumps(rec) + "\n")
            print(f"[{i}/{len(rows)}] {row['commit_url'].split('/')[-1][:8]}")
            print(f"    their AMG: {row['AMG'].splitlines()[0][:90]}")
            print(f"    our   AMG: {amg.splitlines()[0][:90]}")
    print(f"\nWrote {len(rows)} wiring-gate rows -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bench", "omega381"], default="bench")
    ap.add_argument("--base-url", default=os.getenv("SLM_BASE_URL", "http://0.0.0.0:8001/v1"))
    ap.add_argument("--api-key", default=os.getenv("SLM_API_KEY", "lm-studio"))
    ap.add_argument("--model", default=os.getenv("SLM_MODEL", "casperhansen/llama-3-8b-instruct-awq"))
    ap.add_argument("--per-tier", type=int, default=6, help="bench mode: stratified picks per tier")
    ap.add_argument("--shas", default="", help="bench mode: comma-separated shas to run instead of sampling")
    ap.add_argument("--n", type=int, default=5, help="omega381 mode: number of rows")
    ap.add_argument("--truncate", action="store_true",
                    help="DEVIATION #6 (opt-in): truncate the diff to fit context instead of OMEGA's "
                         "faithful skip-on-overflow. Shorthand for --trunc-strategy smart.")
    ap.add_argument("--trunc-strategy", choices=["none", "blind", "smart"], default="none",
                    help="none=faithful skip; blind=head token cut (S0 baseline); "
                         "smart=structure-aware proportional per-file hunk selection (default when --truncate)")
    ap.add_argument("--diff-budget-tokens", type=int, default=0,
                    help="diff token budget; 0 = AUTO from --ctx-window (shrink just enough to fit both calls)")
    ap.add_argument("--ctx-window", type=int, default=16384,
                    help="target context window for AUTO budget (matches the served --max-model-len)")
    ap.add_argument("--max-ctx-chars", type=int, default=4000,
                    help="char cap per PR/issue text block when truncating")
    ap.add_argument("--out", default="candidate_B.jsonl")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    if args.mode == "bench":
        run_bench(client, args.model, args)
    else:
        run_omega381(client, args.model, args)


if __name__ == "__main__":
    main()
