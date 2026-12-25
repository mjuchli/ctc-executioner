"""Can a saved model be used with the current settings?

A model fixes the shape of what it sees and what it can do (observation
shape, number of actions, network size): a mismatch makes loading fail.
Other settings change what its inputs and actions *mean* (price units,
side, horizon, decision interval, ...): a mismatch loads fine but the model
acts on wrong assumptions. The settings a model was trained with are taken
from the config.json of its run folder, when it has one.
"""

import json
import os

from stable_baselines3.common.save_util import load_from_zip_file

# Env settings that change the meaning of the model's inputs or actions.
MEANING = {
    "side": "side",
    "level_unit": "price level unit",
    "level_min": "lowest price level",
    "level_max": "highest price level",
    "level_step": "price level step",
    "inventory": "inventory",
    "horizon": "horizon",
    "step_seconds": "decision interval",
    "fill_model": "fill model",
    "reward": "reward",
    "market_impact": "market impact",
}
# Defaults of settings added after older runs were saved, as they behaved then.
LEGACY = {"level_unit": "usd", "market_impact": "step", "fill_model": "original", "reward": "original",
          "features": "state", "smoothing": "none", "smoothing_window": 5}
# Settings that change what the model sees: a model cannot be used with others.
INPUTS = {"features": "feature representation", "smoothing": "smoothing", "smoothing_window": "smoothing window"}


def model_file_problem(path):
    """Why the file at path is not a complete saved model, or "" if it looks like one. Cheap: reads only the
    archive's directory. A job killed while it was saving leaves a truncated archive, and which of its
    contents Python then finds depends on what happens to be at the end of the file."""
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
    except (OSError, zipfile.BadZipFile) as e:
        return "not a readable archive (%s)" % e
    missing = [n for n in ("data", "policy.pth") if n not in names]
    if missing:
        return "incomplete (no %s): the job that saved it was probably stopped while saving" % ", ".join(missing)
    return ""


def check_model(path, cfg):
    """(errors, warnings) for continuing training or evaluating the model at
    path with RunConfig cfg. Errors make loading fail or are certain to be
    wrong; warnings mean the model was trained under different assumptions."""
    from ctc_app.core.episodes import make_env

    errors, warnings = [], []
    if not os.path.exists(path):
        return ["Model file not found: %s" % path], []
    problem = model_file_problem(path)
    if problem:
        return ["The model file %s is %s." % (path, problem)], []
    try:
        data, _, _ = load_from_zip_file(path, load_data=True, custom_objects={"policy_kwargs": {}}, device="cpu")
    except Exception as e:
        return ["Cannot read model %s: %s" % (path, e)], []

    env = make_env(cfg.env)
    model_actions = data["action_space"].n
    if model_actions != env.action_space.n:
        errors.append(
            "The model chooses between %d price levels, the settings give %d (levels %d to %d, step %d)."
            % (model_actions, env.action_space.n, cfg.env.level_min, cfg.env.level_max, cfg.env.level_step)
        )
    model_obs = tuple(data["observation_space"].shape)
    if model_obs != tuple(env.observation_space.shape):
        errors.append(
            "The model sees %s values per decision, the settings give %s (lookback %d states, %d book levels)."
            % ("×".join(map(str, model_obs)), "×".join(map(str, env.observation_space.shape)),
               cfg.env.lookback, cfg.env.book_size)
        )

    run_config = os.path.join(os.path.dirname(path), "config.json")
    if not os.path.exists(run_config):
        warnings.append("The settings this model was trained with are unknown (no config.json next to it).")
        return errors, warnings
    with open(run_config) as f:
        trained = json.load(f)
    more_errors, more_warnings = check_trained_config(trained, cfg, shapes=False)
    return errors + more_errors, warnings + more_warnings


def _actions(env):
    return len(range(env["level_min"], env["level_max"] + 1, env["level_step"]))


def check_trained_config(trained, cfg, shapes=True):
    """Like check_model, from the run config a model was trained with only
    (cheap: does not open the model file). trained: the run's config dict."""
    from ctc_app.core.config import SIM_VERSION

    errors, warnings = [], []
    version = trained.get("sim_version", 1)
    if version != SIM_VERSION:
        errors.append("Trained with an older simulator (version %d, current %d): it saw different inputs."
                      % (version, SIM_VERSION))
    env_then = {**LEGACY, **trained.get("env", {})}
    if shapes:
        now = {"level_min": cfg.env.level_min, "level_max": cfg.env.level_max, "level_step": cfg.env.level_step}
        if _actions(env_then) != _actions(now):
            errors.append("The model chooses between %d price levels, the settings give %d."
                          % (_actions(env_then), _actions(now)))
        if (env_then["lookback"], env_then["book_size"]) != (cfg.env.lookback, cfg.env.book_size):
            errors.append("The model sees lookback %d / %d book levels, the settings have %d / %d."
                          % (env_then["lookback"], env_then["book_size"], cfg.env.lookback, cfg.env.book_size))
    for key, label in INPUTS.items():
        then, now = env_then.get(key), getattr(cfg.env, key)
        if then != now:
            errors.append("The model saw %s %s, the settings have %s." % (label, then, now))
    for key, label in MEANING.items():
        then, now = env_then.get(key), getattr(cfg.env, key)
        if then is not None and then != now:
            warnings.append("Trained with %s %s, the settings have %s." % (label, then, now))
    algorithm_then = trained.get("train", {}).get("algorithm", "DQN")
    if algorithm_then != cfg.train.algorithm:
        errors.append("The model was trained with %s, the settings have %s." % (algorithm_then, cfg.train.algorithm))
    if cfg.train.algorithm == "QR-DQN" and trained.get("train", {}).get("n_quantiles", 50) != cfg.train.n_quantiles:
        errors.append("The model has %s quantiles, the settings have %d."
                      % (trained.get("train", {}).get("n_quantiles", 50), cfg.train.n_quantiles))
    units_then = trained.get("train", {}).get("lstm_units")
    if units_then is not None and units_then != cfg.train.lstm_units:
        errors.append("The model has %d LSTM units, the settings have %d." % (units_then, cfg.train.lstm_units))
    source_then = trained.get("data", {}).get("source", "files")
    if source_then != cfg.data.source:
        names = {"files": "order book files", "market": "market data", "synthetic": "a synthetic market"}
        warnings.append("Trained on %s, the settings use %s." % (names.get(source_then, source_then),
                                                                 names.get(cfg.data.source, cfg.data.source)))
    return errors, warnings
