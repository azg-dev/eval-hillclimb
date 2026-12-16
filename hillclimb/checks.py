"""Checks: concrete, per-input assertions (fix 1) plus deterministic floors (fix 5).

Check kinds:
  - llm:        graded by the model against the check's assertion text.
  - word_limit: deterministic; reply must stay under max_words.
"""
import json
import re


def word_count(text):
    return len(text.split())


def run_deterministic(check, reply):
    if check["type"] == "word_limit":
        return word_count(reply) <= int(check["max_words"])
    raise ValueError(f"unknown deterministic check type: {check['type']}")


def _extract_json(text):
    """Pull the first JSON object out of a model response, fence-tolerant."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"no JSON object in grader response: {text[:200]!r}")
    return json.loads(text[start:end + 1])


def build_batch_grade_prompt(items_with_replies):
    """One grader call grades every reply against all of its llm checks.

    items_with_replies: list of dicts {item, reply} where item comes from the
    eval set. Returns the user-message text for the grader call.
    """
    blocks = []
    for entry in items_with_replies:
        item, reply = entry["item"], entry["reply"]
        checks = [c for c in item["checks"] if c["type"] == "llm"]
        check_lines = "\n".join(f'  - id "{c["id"]}": {c["assert"]}' for c in checks)
        blocks.append(
            f'=== ITEM "{item["id"]}" ===\n'
            f'FACTS YOU MAY RELY ON (ground truth):\n{item.get("facts", "(none)")}\n\n'
            f'CUSTOMER MESSAGE:\n{item["question"]}\n\n'
            f'ASSISTANT REPLY UNDER REVIEW:\n{reply}\n\n'
            f'CHECKS (judge each strictly; pass only if unambiguously satisfied):\n{check_lines}')
    return (
        "You are a strict eval grader. For each item below, judge each check as "
        "true (pass) or false (fail) based only on the reply and the ground-truth "
        "facts. A check fails if the reply contradicts the facts, invents details, "
        "or only partially satisfies the assertion.\n\n"
        + "\n\n".join(blocks)
        + '\n\nRespond with ONLY this JSON object, no prose:\n'
          '{"items": [{"id": "<item id>", "results": [{"id": "<check id>", "pass": true}]}]}'
    )


def parse_batch_grade_response(text):
    data = _extract_json(text)
    out = {}
    for item in data.get("items", []):
        out[item["id"]] = {r["id"]: bool(r["pass"]) for r in item.get("results", [])}
    return out
