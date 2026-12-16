"""Run the eval: generate replies, grade them, score the split.

Grading is batched: one grader call per run covers every reply's llm checks,
which keeps the whole loop inside the free tier's daily request budget.
Deterministic checks are scored locally and cost no requests.
"""
import json

from .checks import (build_batch_grade_prompt, parse_batch_grade_response,
                     run_deterministic, word_count)

_MOCK_VAGUE_REPLY = (
    "Thank you so much for reaching out to us. We truly value you as a customer "
    "and want you to know that we take every single message extremely seriously. "
    "Our dedicated support team is carefully reviewing your request and will make "
    "sure it is handled with the utmost care and attention it deserves.")
_MOCK_DIRECT_REPLY = (
    "DIRECT ANSWER: your order arrives 2026-12-19 and here is exactly what happens "
    "next.")


def mock_reply_for(system_prompt):
    if "first sentence" in system_prompt.lower():
        return _MOCK_DIRECT_REPLY
    return _MOCK_VAGUE_REPLY


def mock_grade_for(entries):
    items = []
    for e in entries:
        results = []
        for c in e["item"]["checks"]:
            if c["type"] != "llm":
                continue
            a = c["assert"].lower()
            needs_lead = "first sentence" in a or "lead" in a
            ok = (not needs_lead) or e["reply"].startswith("DIRECT ANSWER:")
            results.append({"id": c["id"], "pass": ok})
        items.append({"id": e["item"]["id"], "results": results})
    return json.dumps({"items": items})


def score_split(items, replies, grade_raw):
    """Score a split from collected replies and the raw grader response.

    Returns (score, detail, stats); detail maps item id to reply, per-check
    booleans and word count.
    """
    graded = parse_batch_grade_response(grade_raw) if grade_raw else {}
    passed = total = 0
    detail = {}
    for item in items:
        reply = replies[item["id"]]
        item_results = {}
        for check in item["checks"]:
            if check["type"] == "llm":
                ok = graded.get(item["id"], {}).get(check["id"], False)
            else:
                ok = run_deterministic(check, reply)
            item_results[check["id"]] = ok
            total += 1
            passed += 1 if ok else 0
        detail[item["id"]] = {"reply": reply, "checks": item_results,
                              "words": word_count(reply)}
    score = passed / total if total else 0.0
    stats = {"avg_words": (sum(d["words"] for d in detail.values()) / len(detail))
             if detail else 0.0,
             "checks_passed": passed, "checks_total": total}
    return score, detail, stats


def grade_prompt_for(items, replies):
    entries = [{"item": i, "reply": replies[i["id"]]} for i in items
               if any(c["type"] == "llm" for c in i["checks"])]
    return build_batch_grade_prompt(entries), entries


def failures_from(detail, items):
    """Extract failing (reply, check) pairs for the prompt editor."""
    by_id = {i["id"]: i for i in items}
    failures = []
    for item_id, d in detail.items():
        item = by_id[item_id]
        for check in item["checks"]:
            if check["type"] == "llm" and not d["checks"].get(check["id"], False):
                failures.append({"item_id": item_id, "question": item["question"],
                                 "reply": d["reply"], "failed_assert": check["assert"]})
    return failures
