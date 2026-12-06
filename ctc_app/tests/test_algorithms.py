"""Tests of the learning algorithms."""

import json

import pytest
import torch as th

from ctc_app.core import engine
from ctc_app.core.algorithms import DoubleDQN
from ctc_app.core.compat import check_trained_config
from ctc_app.core.config import RunConfig
from ctc_app.core.episodes import AGENT
from ctc_app.core.runs import Run


class _Fixed(th.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = th.tensor(values, dtype=th.float32)

    def forward(self, obs):
        return self.values


def test_double_dqn_target():
    model = DoubleDQN.__new__(DoubleDQN)  # only next_q_values is used
    # Online network prefers action 2, target network would prefer action 0.
    model.q_net = _Fixed([[1.0, 0.0, 5.0], [0.0, 3.0, 1.0]])
    model.q_net_target = _Fixed([[9.0, 4.0, 2.0], [7.0, 6.0, 8.0]])
    v = model.next_q_values(None)
    assert v.tolist() == [[2.0], [6.0]]  # target's value of the online network's choice
    # Plain DQN would take the target's maximum: [9, 8] (the overestimate).
    model.q_net = model.q_net_target
    assert model.next_q_values(None).tolist() == [[9.0], [8.0]]  # same networks: same as DQN


def small_config(name, algorithm):
    cfg = RunConfig(name=name)
    cfg.data.source = "synthetic"
    cfg.data.syn_train_hours = cfg.data.syn_test_hours = 0.5
    cfg.train.algorithm = algorithm
    cfg.train.episodes = 120
    cfg.train.learning_starts = 100
    cfg.train.lstm_units = 16
    cfg.eval.episodes = 10
    return cfg


@pytest.mark.parametrize("algorithm", ["DQN", "Double DQN", "QR-DQN"])
def test_each_algorithm_trains_saves_loads_and_evaluates(tmp_path, algorithm):
    cfg = small_config("alg", algorithm)
    run = Run.create(cfg, root=str(tmp_path))
    model = engine.train(cfg, run, lambda e: None)
    assert type(model).__name__ == {"DQN": "DQN", "Double DQN": "DoubleDQN", "QR-DQN": "QRDQN"}[algorithm]
    loaded = engine.load_model(run.model_path, cfg.train)
    assert type(loaded) is type(model)
    result = engine.evaluate(cfg, None, lambda e: None, model=loaded)
    assert result["algorithm"] == algorithm and AGENT in result["summary"]


def test_algorithm_mismatch_is_refused():
    trained = small_config("a", "QR-DQN").to_dict()
    errors, _ = check_trained_config(trained, small_config("b", "DQN"))
    assert any("trained with QR-DQN" in e for e in errors)


def test_results_saved_with_the_old_agent_name_still_load(tmp_path):
    cfg = small_config("old", "DQN")
    run = Run.create(cfg, root=str(tmp_path))
    old = {"strategies": ["Market order now", "Agent (DQN)"], "baseline": "Market order now",
           "summary": {"Market order now": {}, "Agent (DQN)": {}}, "comparisons": {"Agent (DQN)": {}},
           "records": {"Market order now": [], "Agent (DQN)": [{"policy": "Agent (DQN)"}]}}
    with open(run.file("eval.json"), "w") as f:
        json.dump(old, f)
    result = run.eval()
    assert result["strategies"] == ["Market order now", AGENT]
    assert AGENT in result["summary"] and AGENT in result["comparisons"]
    assert result["records"][AGENT][0]["policy"] == AGENT and result["algorithm"] == "DQN"
