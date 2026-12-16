"""The hill-climbing loop with all five fixes wired together.

Fix 1 (concrete checks)  -> checks.py: per-input assertions, never "be helpful".
Fix 2 (real inputs)      -> evalset: realistic edge-case inputs with ground-truth
                            facts the grader may rely on.
Fix 3 (noise floor)      -> baseline is run `noise_runs` times per split; the
                            low-high gap is the noise. A change counts only if it
                            beats the gap.
Fix 4 (train/test split) -> evalset.split_train_test; the editor only sees train
                            failures. A candidate is kept only if BOTH train and
                            test rise above the noise gap.
Fix 5 (floors)           -> guard metrics (avg reply length) must stay within the
                            configured factor of baseline; violations undo the change.
"""
import json
import os
import time

from .checks import word_count
from .editor import build_editor_prompt, parse_new_prompt
from .evalset import load_evalset, split_train_test
from .openrouter import OpenRouterClient
from .runner import failures_from, run_split


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def run(config, api_key, mock=False):
    cfg = config
    data = load_evalset(cfg["evalset"])
    items = data["items"]
    with open(cfg["initial_prompt_file"], "r", encoding="utf-8") as fh:
        prompt = fh.read().strip()

    train, test = split_train_test(items, cfg["train_fraction"], cfg["seed"])
    client = OpenRouterClient(
        api_key=api_key, model=cfg["model"], base_url=cfg["base_url"],
        min_interval_s=cfg["min_interval_s"], mock=mock)

    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(cfg["runs_dir"], ("mock-" if mock else "") + run_id)
    os.makedirs(out_dir, exist_ok=True)
    log = {"run_id": run_id, "model": cfg["model"], "mock": mock,
           "train_ids": [i["id"] for i in train], "test_ids": [i["id"] for i in test],
           "noise_runs": cfg["noise_runs"], "rounds": []}

    def evaluate(prompt_text, mock_gen=None, mock_grade=None):
        tr = run_split(client, prompt_text, train, cfg["gen_max_tokens"],
                       cfg["grade_max_tokens"], cfg["temperature"],
                       mock_gen=mock_gen, mock_grade=mock_grade)
        te = run_split(client, prompt_text, test, cfg["gen_max_tokens"],
                       cfg["grade_max_tokens"], cfg["temperature"],
                       mock_gen=mock_gen, mock_grade=mock_grade)
        return tr, te

    # --- Baseline + noise floor (fix 3) -------------------------------------
    train_scores, test_scores = [], []
    base_train, base_test = None, None
    for _ in range(cfg["noise_runs"]):
        (ts, td, tstat), (es, ed, estat) = evaluate(prompt)
        train_scores.append(ts)
        test_scores.append(es)
        base_train, base_test = td, ed  # keep last run's detail for failures
    noise_train = max(train_scores) - min(train_scores)
    noise_test = max(test_scores) - min(test_scores)
    cur_train, cur_test = mean(train_scores), mean(test_scores)
    floors = {
        "max_avg_words": cfg["floors"]["max_avg_words_factor"] * mean(
            [word_count(d["reply"]) for d in {**base_train, **base_test}.values()]),
    }
    log["baseline"] = {"train_scores": train_scores, "test_scores": test_scores,
                       "train_mean": cur_train, "test_mean": cur_test,
                       "noise_train": noise_train, "noise_test": noise_test,
                       "floors": floors}

    # --- Climbing rounds -----------------------------------------------------
    for rnd in range(1, cfg["max_rounds"] + 1):
        failures = failures_from(base_train, train)
        if not failures:
            log["rounds"].append({"round": rnd, "decision": "stop",
                                  "reason": "no train failures left"})
            break
        editor_prompt = build_editor_prompt(prompt, failures)
        raw_new = client.chat([{"role": "user", "content": editor_prompt}],
                              max_tokens=cfg["gen_max_tokens"] * 4,
                              temperature=cfg["temperature"],
                              mock_response=(cfg.get("mock_editor_response") or
                                             prompt + "\nAlways give the direct answer "
                                             "in the first sentence."))
        candidate = parse_new_prompt(raw_new, prompt)

        (cts, ctd, ctstat), _ = (None, None, None), None
        cts, ctd, ctstat = run_split(client, candidate, train, cfg["gen_max_tokens"],
                                     cfg["grade_max_tokens"], cfg["temperature"])
        round_log = {"round": rnd, "candidate_prompt": candidate,
                     "train_score": cts, "train_delta": cts - cur_train}
        if cts - cur_train <= noise_train:
            round_log["decision"] = "undo"
            round_log["reason"] = ("train gain %.3f does not beat noise gap %.3f"
                                   % (cts - cur_train, noise_train))
            log["rounds"].append(round_log)
            continue
        ces, ced, cestat = run_split(client, candidate, test, cfg["gen_max_tokens"],
                                     cfg["grade_max_tokens"], cfg["temperature"])
        avg_words = mean([d["words"] for d in {**ctd, **ced}.values()])
        round_log.update({"test_score": ces, "test_delta": ces - cur_test,
                          "avg_words": avg_words})
        if ces - cur_test <= noise_test:
            round_log["decision"] = "undo"
            round_log["reason"] = ("test gain %.3f does not beat noise gap %.3f "
                                   "(overfit to train)" % (ces - cur_test, noise_test))
        elif avg_words > floors["max_avg_words"]:
            round_log["decision"] = "undo"
            round_log["reason"] = ("floor breached: avg words %.1f > %.1f"
                                   % (avg_words, floors["max_avg_words"]))
        else:
            round_log["decision"] = "keep"
            round_log["reason"] = "train and test both beat the noise gap; floors hold"
            prompt, cur_train, cur_test = candidate, cts, ces
            base_train, base_test = ctd, ced
        log["rounds"].append(round_log)

    log["final"] = {"prompt": prompt, "train_mean": cur_train, "test_mean": cur_test,
                    "requests_made": client.requests_made}
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2)
    with open(os.path.join(out_dir, "final_prompt.txt"), "w", encoding="utf-8") as fh:
        fh.write(prompt + "\n")
    return log, out_dir
