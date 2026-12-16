# eval-hillclimb

Eval hill climbing with the five fixes from Anthropic's
["Hill climbing with Claude Code"](https://www.youtube.com/watch?v=rjI-Xieb9v8)
(Dec 2026; companion post: <https://claude.dev/blog/automating-eval-design-and-hillclimbing/>),
wired to free models on OpenRouter. Default model: Muse Ember 1.1
(`meta/muse-ember-1.1:free`).

Hill climbing an eval means: read the replies that fail, edit the system prompt,
re-run the eval, keep the change if the score rises. The video shows that the
naive loop climbs the proxy, not the real thing, and fixes it five ways. Each
fix maps to code here:

| # | Fix | Where |
|---|-----|-------|
| 1 | Concrete checks, not "thorough and helpful" | `evals/*/evalset.json` per-input `assert` strings, graded strictly by `hillclimb/checks.py` |
| 2 | Real inputs, incl. edge cases | the demo eval set's ground-truth `facts` (shipped-order address change, repeat-contact angry customer, ...), shown to the assistant as order context and to the grader as truth |
| 3 | Measure the noise | `noise_runs` baseline repeats per split; a change counts only if it beats the low-high gap (`hillclimb/climb.py`) |
| 4 | Train/test split | `split_train_test` (seeded); the prompt editor only ever sees train failures; a candidate is kept only if BOTH train and test beat the noise gap |
| 5 | One goal, floors on the rest | climbing quality while `floors.max_avg_words_factor` caps reply bloat; a breach undoes the change |

## Quickstart

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=sk-or-...        # or pass --key-file
python -m hillclimb run --config config.demo.json
```

Offline plumbing test (no API calls, exercises keep/stop/undo logic):

```bash
python -m hillclimb run --config config.demo.json --mock
```

Each run writes `runs/<timestamp>/run.json` (baseline scores, noise gaps, every
round's candidate prompt, score deltas, keep/undo decision and reason) and
`final_prompt.txt`.

## Demo target

A support assistant for the fictional Aurora Outdoors store, starting from a
deliberately vague prompt ("Be thorough and helpful."). Six realistic inputs
(train/test split 4/2 by seed), each with concrete checks such as "the first
sentence states the delivery date" and "does not invent a restocking fee".
The loop proposes prompt edits from train failures only and keeps them per the
rules above.

## Free-tier budget

OpenRouter free models are capped per day (50 requests/day on a zero-credit
account, shared across every key on the account; check yours at `GET /api/v1/key`
under `free_model_daily_requests`; resets midnight UTC). The demo is sized to
fit: grading is batched to one call per split per run, so a full demo run
(3 noise runs + 2 rounds) costs ~33 requests. The client paces requests
(`min_interval_s`) and honours `Retry-After` on 429s.

Ember 1.1 quirk: reasoning is mandatory and cannot be disabled. Without a cap
the model can spend the entire `max_tokens` budget on reasoning and return
empty content, so every request sets `reasoning: {"effort": "low"}`
(`reasoning_effort` in config) and generation gets a larger token budget.

## Configuration

Everything is in `config.demo.json` — model, base URL, eval set path, initial
prompt file, train fraction and seed, noise runs, max rounds, temperature
(generation; grading is always temperature 0), token caps, request pacing, and
the floor factor. Point it at your own eval set and prompt to climb something real.

## Dependencies and adoption

- `requests==2.34.2` — the only dependency, used for the OpenRouter HTTP API.
  Pinned exact. Chosen over httpx because it is the most widely adopted Python
  HTTP client, needs no async runtime, and the API surface used here is two
  POST calls; anything heavier would be dead weight. Everything else is the
  Python 3.10+ standard library.

## Mock mode

`--mock` runs the whole loop offline: canned vague replies, a heuristic grader,
and a scripted editor, so CI can verify the keep/undo/floor/stop decisions
without spending API budget.
