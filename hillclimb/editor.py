"""Prompt editor: the model reads train-split failures and rewrites the prompt.

This is the climbing step: each round proposes exactly one candidate prompt.
The candidate is judged by the runner, never by the editor's own claim.
"""
import re


def build_editor_prompt(current_prompt, failures):
    blocks = []
    for f in failures:
        blocks.append(
            f'--- item "{f["item_id"]}" ---\n'
            f'CUSTOMER MESSAGE:\n{f["question"]}\n\n'
            f'ASSISTANT REPLY (scored):\n{f["reply"]}\n\n'
            f'FAILED CHECK:\n{f["failed_assert"]}')
    return (
        "You are improving the system prompt of a support assistant. The current "
        "prompt is:\n\n<current_prompt>\n" + current_prompt + "\n</current_prompt>\n\n"
        "Below are replies that failed concrete eval checks. Rewrite the system "
        "prompt so the failures stop, while keeping the assistant's role and tone. "
        "Make the smallest effective set of changes; do not mention specific "
        "customers, orders, or dates from the examples.\n\n"
        + "\n\n".join(blocks)
        + "\n\nOutput ONLY the new system prompt, wrapped exactly like:\n"
          "<prompt>\n...\n</prompt>")


def parse_new_prompt(text, fallback):
    m = re.search(r"<prompt>\s*(.*?)\s*</prompt>", text, re.DOTALL)
    if m and m.group(1).strip():
        return m.group(1).strip()
    # Fallback: use the whole response if it looks like a prompt, else keep old.
    stripped = text.strip()
    return stripped if stripped else fallback
