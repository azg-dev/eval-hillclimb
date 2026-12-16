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


def _mock_reply(system_prompt):
    if "first sentence" in system_prompt.lower():
        return _MOCK_DIRECT_REPLY
    return _MOCK_VAGUE_REPLY


def _mock_grade(entries):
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


def generate_reply(client, system_prompt, question, max_tokens, temperature,
                   mock_reply=None):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    return client.chat(messages, max_tokens=max_tokens, temperature=temperature,
                       mock_response=mock_reply)


def run_split(client, system_prompt, items, gen_max_tokens, grade_max_tokens,
              temperature, mock_gen=None, mock_grade=None):
    """One full pass over a split. Returns (score, detail, stats)."""
    entries, replies = [], {}
    if client.mock and mock_gen is None:
        mock_gen = _mock_reply(system_prompt)
    for item in items:
        reply = generate_reply(client, system_prompt, item["question"],
                               gen_max_tokens, temperature, mock_reply=mock_gen)
        replies[item["id"]] = reply
        entries.append({"item": item, "reply": reply})

    graded = {}
    llm_entries = [e for e in entries
                   if any(c["type"] == "llm" for c in e["item"]["checks"])]
    if llm_entries:
        if client.mock and mock_grade is None:
            mock_grade = _mock_grade(llm_entries)
        prompt = build_batch_grade_prompt(llm_entries)
        raw = client.chat([{"role": "user", "content": prompt}],
                          max_tokens=grade_max_tokens, temperature=0.0,
                          mock_response=mock_grade)
        graded = parse_batch_grade_response(raw)

    passed = total = 0
    detail = {}
    for e in entries:
        item, reply = e["item"], e["reply"]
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
