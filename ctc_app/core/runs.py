"""Persistence of runs.

runs/<timestamp>-<name>/
    config.json            settings of the run
    train_episodes.jsonl   one episode record per line, appended while training
    eval.json              evaluation summary, comparisons and episode records
    model.zip              trained model
    log.txt                log messages of the run
"""

import json
import math
import os
import re
from datetime import datetime

from ctc_app.core.config import RunConfig

# CTC_APP_RUNS redirects the runs folder, e.g. for automated tests.
RUNS_DIR = os.environ.get("CTC_APP_RUNS", "runs")


def _clean(obj):
    """JSON cannot represent NaN; store it as null."""
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def _rename_legacy_agent(result):
    """Results saved before 2026-12-03 call the agent "Agent (DQN)"."""
    from ctc_app.core.episodes import AGENT, LEGACY_AGENT

    if LEGACY_AGENT not in result.get("summary", {}):
        return result
    result["strategies"] = [AGENT if n == LEGACY_AGENT else n for n in result["strategies"]]
    for key in ("summary", "comparisons", "records"):
        if LEGACY_AGENT in result.get(key, {}):
            result[key][AGENT] = result[key].pop(LEGACY_AGENT)
    for rec in result.get("records", {}).get(AGENT, []):
        rec["policy"] = AGENT
    result.setdefault("algorithm", "DQN")
    return result


class Run:
    def __init__(self, path):
        self.path = path

    @staticmethod
    def create(config, root=RUNS_DIR):
        os.makedirs(root, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9_.-]+", "-", config.name).strip("-") or "run"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = os.path.join(root, "%s-%s" % (stamp, name))
        n = 1
        while os.path.exists(path):
            n += 1
            path = os.path.join(root, "%s-%s-%d" % (stamp, name, n))
        os.makedirs(path)
        run = Run(path)
        from ctc_app.core.config import SIM_VERSION

        config.sim_version = SIM_VERSION  # the simulator this run uses
        config.save(run.file("config.json"))
        return run

    def file(self, name):
        return os.path.join(self.path, name)

    @property
    def name(self):
        return os.path.basename(self.path)

    @property
    def model_path(self):
        return self.file("model.zip")

    def has_model(self):
        return os.path.exists(self.model_path)

    def config(self):
        return RunConfig.load(self.file("config.json"))

    def append_train_episode(self, record):
        with open(self.file("train_episodes.jsonl"), "a") as f:
            f.write(json.dumps(_clean(record)) + "\n")

    def train_episodes(self):
        path = self.file("train_episodes.jsonl")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def save_eval(self, result):
        with open(self.file("eval.json"), "w") as f:
            json.dump(_clean(result), f)

    def eval(self):
        path = self.file("eval.json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return _rename_legacy_agent(json.load(f))

    def log(self, message):
        with open(self.file("log.txt"), "a") as f:
            f.write(message + "\n")


def list_runs(root=RUNS_DIR):
    """Runs, most recent first."""
    if not os.path.isdir(root):
        return []
    runs = [
        Run(os.path.join(root, d))
        for d in os.listdir(root)
        if os.path.exists(os.path.join(root, d, "config.json"))
    ]
    return sorted(runs, key=lambda r: r.name, reverse=True)
