"""Eval set loading and deterministic train/test splitting (fix 4)."""
import json
import random


def load_evalset(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    items = data["items"]
    for it in items:
        if not it.get("checks"):
            raise ValueError(f"eval item {it.get('id')} has no checks")
    return data


def split_train_test(items, train_fraction, seed):
    """Deterministic shuffle + split. The climber only ever sees train."""
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    n_train = max(1, min(len(items) - 1, round(len(items) * train_fraction)))
    train = [items[i] for i in sorted(idx[:n_train])]
    test = [items[i] for i in sorted(idx[n_train:])]
    return train, test
