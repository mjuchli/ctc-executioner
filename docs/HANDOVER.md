# Handover log

Read this first when picking up work. Update it after every significant step
(newest entry at the top of "Log").

## Goal

Turn ctc-executioner into a desktop trading app:

1. **Milestone 1 (in progress): historical backtesting.** Select order book
   files in a folder, edit all settings in the UI, train and evaluate with
   live charts, replay every episode's orders and fills, compare against
   baselines, save every run. The app must make it obvious whether the
   algorithm works.
2. Later: live exchange feed and paper trading (keep data source and broker
   pluggable), then production data and trading.

Decisions (made by the user): UI = **PySide6 + pyqtgraph**; milestone 1 =
historical backtesting with a pluggable interface for paper trading.

## How to run

```bash
source venv/bin/activate            # Python 3.15 venv; TensorFlow is optional ([keras] extra)
python -m ctc_app                   # desktop app
python -m pytest ctc_app/tests      # engine tests (15, ~2 s)
python agent_sb3.py                 # legacy script, still works
```

The order book cache lives in `/tmp/ctc-executioner` (diskcache). Runs are
saved under `runs/` (git-ignored).

## Architecture

```
ctc_app/
  core/                 headless engine, no Qt imports
    config.py           RunConfig (data/env/train/eval); every field has a help text for the UI
    datasets.py         scan folder, load books (per-process cache), sample episode starts
    episodes.py         env factory, policies (agent + baselines), episode records, EpisodeRecorder
    engine.py           train() and evaluate(); progress via emit(event dict)
    stats.py            summaries, paired comparisons with 95% CI and win rate
    runs.py             run folders: config.json, train_episodes.jsonl, eval.json, model.zip, log.txt
    worker.py           Job: runs train/evaluate in a spawned process, events via queue, cooperative stop,
                        writes runs/<run>/job.json (pid) while running
    jobs.py             JobManager: queue, max parallel, stop / force stop, orphan detection (job.json + psutil)
  ui/                   PySide6 + pyqtgraph
    app.py              entry point (chdir to project root); ctc_app/__main__.py calls it
    main_window.py      toolbar (Train+Evaluate / Train / Evaluate baselines / Stop), job polling, wiring
    data_panel.py       folder + file table with Train/Test checkboxes, background stats loading
    settings_panel.py   form generated from the config dataclasses (help text = tooltip), presets
    training_view.py    live charts: quality per episode (click → replay), env return, ε + loss, levels chosen
    evaluation_view.py  verdict vs best baseline, summary table, CI bar chart, diff histogram, episode table
    replay_view.py      book spread band, limit orders per step, fills, inventory, step table
    runs_view.py        saved runs: open, use settings, evaluate model, show in Finder
    jobs_panel.py       bottom dock: queued/running/finished/orphaned jobs, progress, CPU, memory, controls
    common.py           strategy colours (Okabe-Ito), formatting, plot styling
  tests/test_core.py    inventory exactness, fill model, level semantics, pairing, stats, book replay
ctc_executioner/agent_utils/sb3_policy.py   LSTM Q-network shared by app and agent_sb3.py
```

Episode record = plain dict (see `episodes.build_record`): start index,
mid/bid/ask at start, every step (t, inventory, level, order type, price,
index range, fills, reward), quantity executed, average price, `quality`
(price improvement over the mid at the start, $/BTC, positive = better),
`quality_bps`, `env_return` (what the RL agent optimizes).

Evaluation runs every strategy on the **same** episodes (seeded), and
compares them pairwise against "market order now" and the agent against the
**best baseline**.

## Simulator facts that matter for judging results

- **Price levels:** positive = more aggressive on both sides, anchored on
  the order's own side of the book: a sell at level L is placed at best ask −
  L × $0.10, a buy at best bid + L × $0.10, and the RL reference price is the
  ask (sell) / bid (buy). This is `ExecutionEnv(priceAnchor=ANCHOR_OWN_SIDE)`,
  which the app always uses. The legacy default `ANCHOR_ASK` anchors buys on
  the ask too (`OrderbookState.getPriceAtLevel`), so a buy at level 0 pays
  the ask and buys can never rest passively; legacy scripts keep it.
  Baselines are named by price ("Limit at ask −1.00", "Limit at bid +1.00").
- **Spread:** the test data's average spread is $11.69, so the default level
  range (±50 = ±$5) never lets a limit order cross the spread; only the final
  market order takes liquidity. Raise "Highest level" above ~120 to allow
  crossing. The default is unchanged so far (open decision).

- Fill model is a setting (`EnvConfig.fill_model`). **realistic** (app
  default): fills at book prices only in the state the order is placed;
  resting orders fill at their limit price; liquidity used is not reused
  within a step. **original**: legacy behaviour, overstates passive
  strategies by $2.5–5/BTC on ob-test (measured on 300 episodes).
- Liquidity can still be reused across steps (each step is a new matching
  period) and there is no queue position model. Results remain optimistic.
- Beating "market order now" proves little: random levels beat it by
  ~$5.9/BTC because a market order pays the spread. Compare with the best
  baseline.
- Trade timestamps in the event files lag book events by exactly 3600 s
  (`Orderbook.TRADE_TS_OFFSET`). Intentional, not a bug.

## Testing the UI without touching the user's data

Drive the app offscreen with **both** overrides, otherwise it reads and
writes the user's real settings (`~/Library/Preferences/com.ctc-executioner.app.plist`)
and creates runs in the project's `runs/`:

```bash
CTC_APP_SETTINGS=/tmp/x/settings.ini CTC_APP_RUNS=/tmp/x/runs QT_QPA_PLATFORM=offscreen python <driver>.py
```

(`QSettings.setDefaultFormat` does NOT redirect `QSettings(org, app)`.)
Never delete run folders by pattern in the project's `runs/`.

## Log

### 2026-11-29 — Job queue, force stop, orphaned jobs

- `core/jobs.py` JobManager + `ui/jobs_panel.py` (bottom dock "Jobs"):
  queue with "run at most N at once" (persisted), per-job status,
  progress, elapsed, CPU, memory, pid; Show / Stop (graceful, or cancel if
  queued) / Force stop (kill; recorded episodes stay, model only if
  training had finished) / ▲▼ reorder / Remove. Toolbar actions queue jobs
  with the settings at that moment; panels stay editable while jobs run;
  the views show the selected job ("Show").
- Each job writes `job.json` (pid) into its run folder; on startup the app
  lists jobs that an earlier session left running (pid alive and a
  multiprocessing python process) and lets you force-stop them; stale files
  are removed. Orphan progress is re-read from the run folder every 3 s.
- Quitting with running/queued jobs asks, then kills them.
- Tests `ctc_app/tests/test_jobs.py` (queue order, cancel, force stop,
  graceful stop saves model, orphan detection) — 28 tests pass in total.
- Verified in the UI offscreen: orphan dialog, queue, stop, force stop.
- **Mistakes (by the agent), now prevented:** UI test drives wrote into the
  user's real app settings (run name "ui-smoke"/"ui-jobs-b", episodes, LSTM
  size); restored to the user's values where known. A cleanup with
  `rm -rf runs/*ui-smoke*` also deleted the user's crashed run
  `20261129-223500-ui-smoke` (228 episodes, no model), not recoverable.
  Hence the env overrides above.

### 2026-11-29 — Episode clock and reward fixed (user hit an AssertionError)

- **Bug (user report):** `AssertionError: state_index >= lookback` in
  `getBidAskFeatures` when training with a 1 s decision interval. Cause: the
  env continued each step from the last state the match engine looked at
  (`i − 1`). With states ~1.1 s apart a 1 s step never advanced, so the
  clock froze; the final market order then stepped one index back, below
  the lookback window. At 10 s it silently shortened episodes (up to one
  state gap per step).
  Fix: `ExecutionEnv` keeps an episode clock (`episodeStartTs`); each
  decision uses `Orderbook.getIndexAtTime(start + elapsed)` (the book as it
  is at that time), and matching runs until the next decision time. Step
  info has `index_end` (last matched) and `index_next`. Test
  `test_decisions_follow_the_episode_clock` (1/5/10 s).
- **Bug: reward double-counted fills.** Original reward = per-step weighted
  (avg − ask) plus, at the end, (avg of ALL fills − ask) again. Early fills
  (mostly below the ask) were penalised twice, so the agent learned to avoid
  them and wait for the market order. Seen in experiments: training quality
  got worse over time, the agent was significantly worse than "limit at
  ask − 2" even in-sample, and left 25–58% to the final market order.
  Fix: `rewardMode=REWARD_SHORTFALL` (app default, setting "Reward"): each
  fill earns (price − arrival mid) × qty / inventory, mirrored for buys;
  rewards sum to the execution quality (tested for both sides).
- Experiments before these fixes (3000 episodes): 21 actions ($0.50) +
  128-unit LSTM train 4× faster (8 vs 1.9 episodes/s) and did slightly
  better than 101 actions / 512 units, but no configuration learned. A
  second round with the fixes (O1 control with old reward, S1 proposed, S2
  8000 episodes, S3 lr 1e-4, S4 101 actions) was stopped at the user's
  request before finishing (it used ~10 GB RAM and 15 cores). **Defaults are
  not changed yet**; rerun these (sequentially or 2 at a time) before
  changing them. Candidate defaults from round 1: level_step 5,
  lstm_units 128, tau 1.0, target_update_interval 500,
  exploration_fraction 0.3, learning_starts 1000, learning_rate 5e-4,
  episodes 3000, eval episodes 500.
- Tooling note: background jobs started with `&` from the Bash tool get
  killed when the call ends (exit 137/143); use `nohup` for long runs.

### 2026-11-29 — Confidence intervals account for overlapping episodes

- Found: evaluation episodes are rolling windows (start anywhere, 100 s
  long), so neighbours share most of their market data (correlation 0.88
  with the next episode). The old intervals treated them as independent and
  were ~4× too narrow; e.g. "limit at ask −2 beats market" looked like
  +7.2 ± 2.0 but is +7.2 ± 7.3.
- `stats.mean_ci(values, records)` now uses a kernel (Newey-West style)
  variance over start times: pair weight = overlap share of the two windows,
  max(0, 1 − |Δt| / horizon), 0 across files; t-distribution with
  `independent_windows − 1` df (time span / horizon + 1 per file). An
  interim fixed-block clustering gave the same numbers within ~3% but had
  arbitrary boundaries. Records carry `start_ts` and `horizon` for this.
- Verdict shows "N episodes (G independent time windows)" and warns when
  G < 30. ob-test.tsv has only ~25 windows: almost nothing is significant
  on it. More test data matters more than any parameter.
- Figure explaining the methods: generated by a scratch script (not in the
  repo); can be recreated from the description above if needed.

### 2026-11-29 — BUY side made the mirror image of SELL

- Found: buys were priced relative to the best ask (like sells), so "limit at
  level 0" paid the ask (52% filled instantly vs 13% for sells) and buyers
  could not post passive orders. Fixed via `priceAnchor` (see Simulator
  facts); reference price for buys is now the bid.
- Test `test_buy_is_the_mirror_image_of_sell`: on a price-mirrored book (bids
  ↔ asks), BUY episodes reproduce SELL episodes exactly (prices, fills,
  quality, env return). Verified it fails with the old anchoring (5 failures).
  18 tests pass.
- UI wording side-neutral (bought/sold, "Executed by final market order",
  ask/bid column in the replay). BUY run driven through the UI offscreen.

### 2026-11-29 — Desktop app, milestone 1 usable

Done:
- Worker process (`core/worker.py`) and the full PySide6 UI (see
  Architecture). Verified by driving the app offscreen
  (`QT_QPA_PLATFORM=offscreen`) through the real start path: 120 training
  episodes streamed live, evaluation of 6 strategies, replay of an episode
  with all strategies overlaid, runs list; screenshots inspected.
- Same seeds give identical results across runs (checked twice, and in
  tests).
- Found while building the replay: level sign convention (see Simulator
  facts). Settings labels and baseline names fixed.
- Engine tests `ctc_app/tests/test_core.py` (15 pass), BUY side covered.
- PySide6-Essentials and pyqtgraph added to requirements/pyproject; README
  has a Desktop App section; `runs/` git-ignored.

First results (120 training episodes, 60 test episodes, realistic fills):
the agent is not distinguishable from the best baseline (−2.0 ± 4.6 $/BTC);
every passive baseline beats the market order. Far more training and test
episodes are needed before drawing conclusions.

Next (suggested order):
1. Longer training runs to see whether the agent learns anything; consider
   a cleaner reward (implementation shortfall vs mid) — the env return and
   execution quality diverge in the training charts.
2. More data (only two files, 2018-02-22, ~2.4 h in total).
3. Order book depth view in the replay (book levels at a chosen time).
4. Paper trading: `MarketDataSource` / `Broker` interfaces, exchange choice.
5. Packaging (PyInstaller / briefcase) if a double-clickable app is wanted.

Known gaps:
- Evaluate-only jobs for a run use the run's env/train settings and the
  current test files/eval settings (by design, the model needs its env).
- Continuing training from a model (`init_model`) restores the saved
  exploration schedule; not exposed in the UI beyond the path.
- Training ≈ 4–5 episodes/s with the default 512-unit LSTM (gradient steps
  dominate), so 10k episodes take ~40 min.

### 2026-11-29 — Engine core for the app

Done:
- `ctc_app/core` (config, datasets, episodes, engine, stats, runs). Smoke
  test: train 20 episodes + evaluate 20 episodes works end to end, run
  folder gets written.
- Env (`gym_ctc_executioner/envs/execution_env.py`):
  - `step()` returns an info dict describing the step (order, price, fills, index range).
  - `reset(options={"orderbook_index": i})` starts at a given state.
  - **Bug fixed:** inventory accounting. Partial fills were subtracted
    twice and the remainder was rounded to the inventory grid, so 29% of
    random episodes sold the wrong quantity (0.6–1.035 BTC instead of 1.0).
    Now the true remainder is tracked; the episode ends after the final
    market order. Verified: 300/300 episodes sell exactly the inventory.
  - Configurable fill model (passed to `Action` → `MatchEngine`).
- `MatchEngine`: `FILL_REALISTIC` model (`matchLimitOrderRealistic`).
  Verified: no fill below the sell limit; resting fills at the limit price.
- LSTM policy moved to `ctc_executioner/agent_utils/sb3_policy.py`;
  `agent_sb3.py` imports it.

Earlier (already committed, see git log): Python 3.15 dependency update,
order book rewrite (43× faster env steps, absolute level sizes, all trades
kept), `.DS_Store` ignored.

Next:
1. Worker process that runs train/evaluate jobs and streams events to the UI.
2. UI: data panel (folder, train/test file selection, file stats), settings
   form generated from the config dataclasses, run controls, training charts
   (reward, rolling mean, epsilon, loss, action histogram), evaluation table
   + verdict, episode replay (book prices, order levels, fills, inventory),
   runs browser.
3. Tests for core (pytest) under `ctc_app/tests`.
4. README section for the app.

Open issues / ideas (not started):
- `Action.getQtyNotExecuted` / `isFilled` still have the double-count bug
  for the legacy scripts (`agent_qlearn.py`, `action_space*.py`); the env no
  longer uses them.
- `matchLimitOrder` (original model) skips the last book level in its
  partial-fill path and fabricates liquidity beyond the book.
- The env's per-step reward mixes weighted partial rewards and the final
  full reward; consider a cleaner reward (e.g. implementation shortfall).
- Paper trading: define `MarketDataSource` / `Broker` interfaces, pick an
  exchange.
- The saved model in `models/` was trained before the order book and
  inventory fixes; retrain.
