"""Driver around the checkpointed engine. Fixes 1-5 map as follows:

Fix 1 (concrete checks)  -> checks.py: per-input assertions, never "be helpful".
Fix 2 (real inputs)      -> evalset: realistic edge-case inputs with ground-truth
                            facts the grader may rely on.
Fix 3 (noise floor)      -> baseline is run `noise_runs` times per split; the
                            low-high gap is the noise. A change counts only if it
                            beats the gap.
Fix 4 (train/test split) -> evalset.split_train_test; the editor only sees train
                            failures. A candidate is kept only if BOTH train and
                            test rise above the noise gap.
Fix 5 (floors)           -> avg reply length must stay within the configured
                            factor of baseline; a breach undoes the change.
"""
import os
import time

from .engine import Engine
from .openrouter import OpenRouterClient


def run(config, api_key, mock=False, state_path=None, deadline_s=None):
    """Run the loop. With state_path+deadline_s, checkpoints and returns
    (None, out_dir, False) when the deadline hits; call again with the same
    state file to resume. Returns (log, out_dir, True) on completion."""
    cfg = config
    client = OpenRouterClient(
        api_key=api_key, model=cfg["model"], base_url=cfg["base_url"],
        min_interval_s=cfg["min_interval_s"], mock=mock)

    state = None
    if state_path and os.path.exists(state_path):
        state = Engine.load_state(state_path)
        out_dir = state.get("out_dir")
    else:
        out_dir = None

    if out_dir is None:
        run_id = time.strftime("%Y%m%d-%H%M%S")
        out_dir = os.path.join(cfg["runs_dir"], ("mock-" if mock else "") + run_id)

    engine = Engine(cfg, client, out_dir, state=state)
    engine.state["out_dir"] = out_dir
    started = time.time()

    while True:
        more = engine.step()
        if state_path:
            engine.save_state(state_path)
        if not more:
            break
        if deadline_s and (time.time() - started) > deadline_s:
            engine.save_state(state_path)
            return None, out_dir, False

    log = engine.write_results()
    if state_path and os.path.exists(state_path):
        os.remove(state_path)
    return log, out_dir, True
