"""Training and evaluation.

Both report progress through emit(event), where an event is a plain dict
with a "type" key, so they can run in a worker process, a script or a test.

Events:
    {"type": "log", "message": str}
    {"type": "train_episode", "record": episode record + episode/timesteps/epsilon/loss}
    {"type": "train_done", "episodes": int, "model_path": str, "stopped": bool}
    {"type": "eval_progress", "done": int, "total": int}
    {"type": "eval_done", "result": {"summary", "comparisons", "records", ...}}
"""

import os
import random
import time

import numpy as np
import torch
from ctc_app.core.algorithms import ALGORITHMS
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from ctc_app.core import stats
from ctc_app.core.datasets import display_name, load_book, sample_episode_starts
from ctc_app.core.episodes import (
    AGENT,
    MARKET_NOW,
    EpisodeRecorder,
    FixedLevelPolicy,
    ModelPolicy,
    RandomPolicy,
    make_env,
    run_episode,
    run_market_now,
)
from ctc_executioner.agent_utils.sb3_policy import LSTMFeatureExtractor


def load_books(keys, emit):
    books = {}
    for key in keys:
        emit({"type": "log", "message": "Loading %s ..." % display_name(key)})
        books[key] = load_book(key, progress=lambda m: emit({"type": "log", "message": m}))
    return books


def policy_kwargs(train_cfg):
    kwargs = {
        "features_extractor_class": LSTMFeatureExtractor,
        "features_extractor_kwargs": {"features_dim": train_cfg.lstm_units},
    }
    if train_cfg.algorithm == "QR-DQN":
        kwargs["n_quantiles"] = train_cfg.n_quantiles
    return kwargs


def resolve_device(device, emit=lambda e: None):
    """The requested device, or cpu if it is not available here."""
    if device == "mps" and not torch.backends.mps.is_available():
        emit({"type": "log", "message": "The Apple GPU (mps) is not available, training on the cpu."})
        return "cpu"
    return device


def load_model(path, train_cfg, env=None, apply_training_settings=False):
    """Loads a saved model. With apply_training_settings (continuing
    training), the learning settings of train_cfg replace the saved ones;
    the network itself (and its size) is what was saved."""
    model_class, policy_class = ALGORITHMS[train_cfg.algorithm]
    custom = {"policy_class": policy_class, "policy_kwargs": policy_kwargs(train_cfg)}
    if apply_training_settings:
        t = train_cfg
        custom.update(
            learning_rate=t.learning_rate,
            buffer_size=t.buffer_size,
            learning_starts=t.learning_starts,
            batch_size=t.batch_size,
            tau=t.tau,
            gamma=t.gamma,
            train_freq=(t.train_freq, "step"),
            gradient_steps=t.gradient_steps,
            target_update_interval=t.target_update_interval,
            exploration_fraction=t.exploration_fraction,
            exploration_initial_eps=t.exploration_initial,
            exploration_final_eps=t.exploration_final,
        )
    model = model_class.load(path, env=env, custom_objects=custom, device=resolve_device(train_cfg.device))
    if apply_training_settings:
        # Otherwise the first step still uses the saved value: SB3 updates
        # the rate only after a step.
        model.exploration_rate = train_cfg.exploration_initial
    return model


def expected_return(model, obs):
    """What the network expects from this state if it acts greedily: the value
    of the best action (for QR-DQN the mean of its quantiles). Compared with
    the actual episode return, it shows over- or underestimation."""
    with torch.no_grad():
        obs_t = model.policy.obs_to_tensor(obs)[0]
        if hasattr(model.policy, "quantile_net"):
            values = model.policy.quantile_net(obs_t).mean(dim=1)  # (1, actions)
        else:
            values = model.policy.q_net(obs_t)  # (1, actions)
        return float(values.max())


class _TrainProgress(BaseCallback):
    def __init__(self, recorder, episodes, emit, run, should_stop):
        super().__init__()
        self.recorder = recorder
        self.episodes = episodes
        self.emit = emit
        self.run = run
        self.should_stop = should_stop
        self.done = 0
        self.stopped = False
        self.t0 = time.time()

    def _on_step(self):
        for record, first_obs in zip(self.recorder.completed, self.recorder.completed_first_obs):
            self.done += 1
            loss = self.model.logger.name_to_value.get("train/loss")
            record.update(
                episode=self.done,
                timesteps=int(self.num_timesteps),
                epsilon=float(self.model.exploration_rate),
                loss=None if loss is None else float(loss),
                elapsed_s=time.time() - self.t0,
                q_estimate=expected_return(self.model, first_obs),
            )
            if self.run is not None:
                self.run.append_train_episode(record)
            self.emit({"type": "train_episode", "record": record})
        self.recorder.completed.clear()
        self.recorder.completed_first_obs.clear()
        if self.done >= self.episodes:
            return False
        if self.should_stop():
            self.stopped = True
            return False
        return True


def train(cfg, run, emit, should_stop=lambda: False):
    """Trains a DQN agent on cfg.data.train_files and saves it to the run."""
    t = cfg.train
    random.seed(t.seed)
    np.random.seed(t.seed)
    torch.manual_seed(t.seed)
    torch.set_num_threads(t.cpu_threads)
    device = resolve_device(t.device, emit)
    books = load_books(cfg.data.train_keys(), emit)

    env = make_env(cfg.env)
    recorder = EpisodeRecorder(env, books, cfg.env, AGENT, np.random.default_rng(t.seed))
    vec_env = DummyVecEnv([lambda: recorder])

    if t.init_model:
        from ctc_app.core.compat import check_model

        errors, warnings = check_model(t.init_model, cfg)
        if errors:
            raise ValueError("Cannot continue from %s:\n%s" % (t.init_model, "\n".join(errors)))
        for w in warnings:
            emit({"type": "log", "message": "Warning: " + w})
        emit({"type": "log", "message": "Continuing training from %s" % t.init_model})
        model = load_model(t.init_model, t, env=vec_env, apply_training_settings=True)
    else:
        model_class, policy_class = ALGORITHMS[t.algorithm]
        model = model_class(
            policy_class,
            vec_env,
            learning_rate=t.learning_rate,
            buffer_size=t.buffer_size,
            learning_starts=t.learning_starts,
            batch_size=t.batch_size,
            tau=t.tau,
            gamma=t.gamma,
            train_freq=(t.train_freq, "step"),
            gradient_steps=t.gradient_steps,
            target_update_interval=t.target_update_interval,
            exploration_fraction=t.exploration_fraction,
            exploration_initial_eps=t.exploration_initial,
            exploration_final_eps=t.exploration_final,
            policy_kwargs=policy_kwargs(t),
            seed=t.seed,
            device=device,
            verbose=0,
        )

    # Training stops after cfg.train.episodes episodes. SB3 counts steps, so
    # learn() gets the most steps these episodes can take; the exploration
    # schedule (a fraction of total steps) refers to this number.
    steps_per_episode = cfg.env.horizon // cfg.env.step_seconds + 1
    total_timesteps = t.episodes * steps_per_episode
    emit({
        "type": "log",
        "message": "Training %s for %d episodes (at most %d steps) on %d dataset(s)."
        % (t.algorithm, t.episodes, total_timesteps, len(books)),
    })
    progress = _TrainProgress(recorder, t.episodes, emit, run, should_stop)
    # log_interval=None: never dump (and clear) the logger, so the latest
    # loss is always readable by the progress callback.
    model.learn(total_timesteps=total_timesteps, callback=progress, log_interval=None)

    model_path = run.model_path if run is not None else None
    if model_path:
        # Write beside it and rename, so that a job killed while saving cannot leave a half-written model.zip.
        partial = model_path[:-len(".zip")] + ".partial.zip"
        model.save(partial)
        os.replace(partial, model_path)
        emit({"type": "log", "message": "Saved model to %s" % model_path})
    emit({"type": "train_done", "episodes": progress.done, "model_path": model_path, "stopped": progress.stopped})
    return model


def make_result(cfg, records, names, with_agent, stopped=False):
    """The evaluation result (what eval.json holds) of episode records per
    strategy; shared by backtests and paper trading sessions."""
    summary = {name: stats.summarize(records[name]) for name in names}
    result = {
        "algorithm": cfg.train.algorithm if with_agent else None,
        "strategies": names,
        "baseline": MARKET_NOW,
        "stopped": stopped,
        "summary": summary,
        "comparisons": {
            name: stats.compare(records[name], records[MARKET_NOW]) for name in names if name != MARKET_NOW
        },
        "records": records,
    }
    # Beating a market order is easy (it pays the spread), so the agent is
    # also compared with the best baseline. The best one is picked on this
    # evaluation, which slightly favours the baseline.
    baselines = [name for name in names if name != AGENT]
    if AGENT in records and baselines and records[AGENT]:
        best = max(baselines, key=lambda name: summary[name]["quality_mean"])
        result["best_baseline"] = best
        result["agent_vs_best"] = stats.compare(records[AGENT], records[best])
    return result


def evaluate(cfg, run, emit, model=None, should_stop=lambda: False):
    """Runs the agent (if given) and all baselines on the same episodes drawn
    from cfg.data.test_files."""
    e = cfg.eval
    books = load_books(cfg.data.test_keys(), emit)
    env = make_env(cfg.env)
    rng = np.random.default_rng(e.seed)
    starts = sample_episode_starts(books, cfg.env.horizon, cfg.env.history(), e.episodes, rng)

    policies = []
    for level in e.limit_levels:
        if level in env.levels:
            policies.append(FixedLevelPolicy(level, cfg.env.side, cfg.env.level_unit))
        else:
            emit({"type": "log", "message": "Skipping baseline level %d: not a selectable level." % level})
    if e.include_random:
        policies.append(RandomPolicy(e.seed))
    if model is not None:
        policies.append(ModelPolicy(model))

    names = [MARKET_NOW] + [p.name for p in policies]
    records = {name: [] for name in names}
    emit({"type": "log", "message": "Evaluating %d strategies on %d episodes." % (len(names), len(starts))})
    stopped = False
    for n, (key, index) in enumerate(starts):
        if should_stop():
            stopped = True
            break
        book = books[key]
        records[MARKET_NOW].append(run_market_now(key, book, index, cfg.env))
        for policy in policies:
            records[policy.name].append(run_episode(env, policy, key, book, index, cfg.env))
        if (n + 1) % 5 == 0 or n + 1 == len(starts):
            emit({"type": "eval_progress", "done": n + 1, "total": len(starts)})

    result = make_result(cfg, records, names, with_agent=model is not None, stopped=stopped)
    if run is not None:
        run.save_eval(result)
    emit({"type": "eval_done", "result": result})
    return result
