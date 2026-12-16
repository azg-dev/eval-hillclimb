"""Checkpointed hill-climbing engine.

The loop runs as a queue of small units (one API call each) plus cheap control
steps. State persists after every unit, so a run can stop at any deadline and
resume with `--state-file` on the next invocation.

Fixes 1-5: see climb.py / README. Keep rule: a candidate is kept only if both
train and test gains beat their noise gaps and the floors hold.
"""
import json
import os
import time

from .checks import word_count
from .editor import build_editor_prompt, parse_new_prompt
from .evalset import load_evalset, split_train_test
from .runner import (failures_from, grade_prompt_for, mock_grade_for,
                     mock_reply_for, score_split)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


class Engine:
    def __init__(self, config, client, out_dir, state=None):
        self.cfg = config
        self.client = client
        self.out_dir = out_dir
        if state is not None:
            self.state = state
            return
        data = load_evalset(config["evalset"])
        with open(config["initial_prompt_file"], "r", encoding="utf-8") as fh:
            prompt = fh.read().strip()
        train, test = split_train_test(data["items"], config["train_fraction"],
                                       config["seed"])
        self.state = {
            "stage": "init", "queue": [], "round": 0,
            "prompt": prompt, "candidate": None,
            "items": data["items"],
            "train_ids": [i["id"] for i in train], "test_ids": [i["id"] for i in test],
            "replies": {},     # phase -> split -> item_id -> reply
            "grades": {},      # phase -> split -> raw grader response
            "editor_raw": None,
            "baseline": None, "rounds": [], "requests_total": 0,
            "cur": {"train_score": None, "test_score": None,
                    "train_detail": None, "test_detail": None},
            "final": None, "done": False,
        }

    # -- helpers -------------------------------------------------------------
    def _split_items(self, split):
        ids = self.state["train_ids"] if split == "train" else self.state["test_ids"]
        by_id = {i["id"]: i for i in self.state["items"]}
        return [by_id[i] for i in ids]

    def _queue_eval(self, phase, split):
        units = []
        for it in self._split_items(split):
            units.append({"kind": "gen", "phase": phase, "split": split,
                          "item": it["id"]})
        units.append({"kind": "grade", "phase": phase, "split": split})
        return units

    def _eval_score(self, phase, split):
        items = self._split_items(split)
        replies = self.state["replies"][phase][split]
        raw = self.state["grades"][phase][split]
        return score_split(items, replies, raw)

    def _gen(self, unit):
        phase, split, item_id = unit["phase"], unit["split"], unit["item"]
        prompt = self.state["candidate"] if phase.startswith("r") else self.state["prompt"]
        item = {i["id"]: i for i in self.state["items"]}[item_id]
        user_msg = item["question"]
        if item.get("facts"):
            # The assistant gets the same ground-truth context the grader uses,
            # like a real support bot with order data. Without it, fact checks
            # (dates, policies) would be unpassable.
            user_msg += "\n\n[Order context - rely on this, do not ask for it]\n" + item["facts"]
        mock_resp = None
        if self.client.mock:
            mock_resp = mock_reply_for(prompt)
        reply = self.client.chat(
            [{"role": "system", "content": prompt},
             {"role": "user", "content": user_msg}],
            max_tokens=self.cfg["gen_max_tokens"],
            temperature=self.cfg["temperature"], mock_response=mock_resp,
            reasoning_effort=self.cfg.get("reasoning_effort", "low"))
        self.state["replies"].setdefault(phase, {}).setdefault(split, {})[item_id] = reply

    def _grade(self, unit):
        phase, split = unit["phase"], unit["split"]
        items = self._split_items(split)
        replies = self.state["replies"][phase][split]
        prompt, entries = grade_prompt_for(items, replies)
        if not entries:
            raw = ""
        else:
            mock_resp = None
            if self.client.mock:
                mock_resp = mock_grade_for(entries)
            raw = self.client.chat([{"role": "user", "content": prompt}],
                                   max_tokens=self.cfg["grade_max_tokens"],
                                   temperature=0.0, mock_response=mock_resp,
                                   reasoning_effort=self.cfg.get("reasoning_effort", "low"))
        self.state["grades"].setdefault(phase, {})[split] = raw

    # -- control -------------------------------------------------------------
    def _control(self):
        s, cfg = self.state, self.cfg
        if s["stage"] == "init":
            q = []
            for i in range(cfg["noise_runs"]):
                q += self._queue_eval(f"base{i}", "train")
                q += self._queue_eval(f"base{i}", "test")
            s["queue"] = q
            s["stage"] = "baseline_work"
            return

        if s["stage"] == "baseline_work":
            n = cfg["noise_runs"]
            train_scores = [self._eval_score(f"base{i}", "train")[0] for i in range(n)]
            test_scores = [self._eval_score(f"base{i}", "test")[0] for i in range(n)]
            last = f"base{n - 1}"
            _, train_detail, _ = self._eval_score(last, "train")
            _, test_detail, _ = self._eval_score(last, "test")
            all_words = [d["words"] for d in {**train_detail, **test_detail}.values()]
            s["baseline"] = {
                "train_scores": train_scores, "test_scores": test_scores,
                "train_mean": mean(train_scores), "test_mean": mean(test_scores),
                "noise_train": max(train_scores) - min(train_scores),
                "noise_test": max(test_scores) - min(test_scores),
                "floors": {"max_avg_words":
                           cfg["floors"]["max_avg_words_factor"] * mean(all_words)}}
            s["cur"] = {"train_score": mean(train_scores),
                        "test_score": mean(test_scores),
                        "train_detail": train_detail, "test_detail": test_detail}
            s["stage"] = "round_control"
            s["round"] = 1
            return

        if s["stage"] == "round_control":
            if s["round"] > cfg["max_rounds"]:
                self._finalize()
                return
            failures = failures_from(s["cur"]["train_detail"], self._split_items("train"))
            if not failures:
                s["rounds"].append({"round": s["round"], "decision": "stop",
                                    "reason": "no train failures left"})
                self._finalize()
                return
            s["queue"] = [{"kind": "editor", "round": s["round"],
                           "failures": failures}]
            s["stage"] = f"round_{s['round']}_editor"
            return

        if s["stage"].endswith("_editor"):
            s["candidate"] = parse_new_prompt(s["editor_raw"], s["prompt"])
            phase = f"r{s['round']}"
            s["queue"] = self._queue_eval(phase, "train")
            s["stage"] = f"round_{s['round']}_train"
            return

        if s["stage"].endswith("_train"):
            b = s["baseline"]
            phase = f"r{s['round']}"
            score, detail, _ = self._eval_score(phase, "train")
            round_log = {"round": s["round"], "candidate_prompt": s["candidate"],
                         "train_score": score, "train_delta": score - s["cur"]["train_score"]}
            s["rounds"].append(round_log)
            if score - s["cur"]["train_score"] <= b["noise_train"]:
                round_log["decision"] = "undo"
                round_log["reason"] = ("train gain %.3f does not beat noise gap %.3f"
                                       % (round_log["train_delta"], b["noise_train"]))
                s["round"] += 1
                s["stage"] = "round_control"
            else:
                s["queue"] = self._queue_eval(phase, "test")
                s["stage"] = f"round_{s['round']}_test"
            return

        if s["stage"].endswith("_test"):
            b = s["baseline"]
            phase = f"r{s['round']}"
            train_score, train_detail, _ = self._eval_score(phase, "train")
            test_score, test_detail, _ = self._eval_score(phase, "test")
            avg_words = mean([d["words"] for d in {**train_detail, **test_detail}.values()])
            round_log = s["rounds"][-1]
            round_log.update({"test_score": test_score,
                              "test_delta": test_score - s["cur"]["test_score"],
                              "avg_words": avg_words})
            if test_score - s["cur"]["test_score"] <= b["noise_test"]:
                round_log["decision"] = "undo"
                round_log["reason"] = ("test gain %.3f does not beat noise gap %.3f "
                                       "(overfit to train)"
                                       % (round_log["test_delta"], b["noise_test"]))
            elif avg_words > b["floors"]["max_avg_words"]:
                round_log["decision"] = "undo"
                round_log["reason"] = ("floor breached: avg words %.1f > %.1f"
                                       % (avg_words, b["floors"]["max_avg_words"]))
            else:
                round_log["decision"] = "keep"
                round_log["reason"] = "train and test both beat the noise gap; floors hold"
                s["prompt"] = s["candidate"]
                s["cur"] = {"train_score": train_score, "test_score": test_score,
                            "train_detail": train_detail, "test_detail": test_detail}
            s["round"] += 1
            s["stage"] = "round_control"
            return

        raise RuntimeError(f"unknown stage: {s['stage']}")

    def _finalize(self):
        s = self.state
        s["final"] = {"prompt": s["prompt"],
                      "train_mean": s["cur"]["train_score"],
                      "test_mean": s["cur"]["test_score"],
                      "requests_made": s["requests_total"]}
        s["done"] = True

    # -- driver --------------------------------------------------------------
    def step(self):
        """Execute one unit of work. Returns False when the run is complete."""
        s = self.state
        if s["done"]:
            return False
        _req_before = self.client.requests_made
        if s["queue"]:
            unit = s["queue"].pop(0)
            if unit["kind"] == "gen":
                self._gen(unit)
            elif unit["kind"] == "grade":
                self._grade(unit)
            elif unit["kind"] == "editor":
                prompt = build_editor_prompt(s["prompt"], unit["failures"])
                mock_resp = None
                if self.client.mock:
                    mock_resp = (s["prompt"] + "\nAlways give the direct answer "
                                 "in the first sentence.")
                s["editor_raw"] = self.client.chat(
                    [{"role": "user", "content": prompt}],
                    max_tokens=self.cfg["gen_max_tokens"] * 4,
                    temperature=self.cfg["temperature"], mock_response=mock_resp,
                    reasoning_effort=self.cfg.get("reasoning_effort", "low"))
            else:
                raise RuntimeError(f"unknown unit: {unit}")
        else:
            self._control()
        s["requests_total"] += self.client.requests_made - _req_before
        return not s["done"]

    def write_results(self):
        os.makedirs(self.out_dir, exist_ok=True)
        s = self.state
        empty = [f"{ph}/{sp}/{iid}" for ph, splits in s["replies"].items()
                 for sp, rep in splits.items()
                 for iid, r in rep.items() if not r.strip()]
        log = {"run_id": os.path.basename(self.out_dir), "model": self.cfg["model"],
               "mock": self.client.mock, "train_ids": s["train_ids"],
               "test_ids": s["test_ids"], "noise_runs": self.cfg["noise_runs"],
               "baseline": s["baseline"], "rounds": s["rounds"], "final": s["final"],
               "empty_replies": empty,
               "replies": s["replies"], "grader_raw": s["grades"]}
        with open(os.path.join(self.out_dir, "run.json"), "w", encoding="utf-8") as fh:
            json.dump(log, fh, indent=2)
        with open(os.path.join(self.out_dir, "final_prompt.txt"), "w",
                  encoding="utf-8") as fh:
            fh.write(s["prompt"] + "\n")
        return log

    def save_state(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.state, fh)

    @staticmethod
    def load_state(path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
