# Handover log

Read this first when picking up work. Update it after every significant step
(newest entry at the top of "Log"). Last full update: 2026-12-01.

## Goal

Turn ctc-executioner into a desktop trading app that makes it obvious whether
the execution agent works:

1. **Milestone 1 — historical backtesting: done.** Desktop app (PySide6 +
   pyqtgraph) with settings in the UI, train/evaluate in background jobs,
   transparent evaluation and episode replay, saved runs.
2. **Milestone 2 — current market data: in progress.** Bitfinex BTC/USD
   history imported from Tardis (1–10 Nov 2026) and usable in the app. Next:
   live collector, trade backfill.
3. Later: paper trading on the live feed (while recording), tiny live orders,
   live trading with risk limits. Design: `docs/DESIGN_MARKET_DATA.md`.

User decisions so far: PySide6 + pyqtgraph; ccxt behind own interfaces;
Bitfinex (preferred) and Kraken; price levels in bps; conservative market
impact with a switch; history via Tardis; data inside the project.

## Status at a glance (end of 2026-12-02 session)

- Branch `ui`. Uncommitted: replay navigation (`ctc_app/ui/evaluation_view.py`,
  `main_window.py`, `replay_view.py`) and this file; everything else committed.
- 55 tests pass (`python -m pytest ctc_app/tests`); `python tools/sanity.py`
  passes rising/oscillating with the default "window" features.
- Simulator version 3: price features "window" (default) / "state", causal
  smoothing (none / moving average / exponential). Training defaults tuned
  for the M5 Max (mps, batch 128, update every 4 steps, LSTM 128): ~390
  steps/s, 3,000 episodes ≈ 1 min.
- **The agent still does not beat the best fixed strategy on Bitfinex**
  (best: 2 bps aggressive, −2.32 bps sell / −1.96 buy vs market −3.27 / −3.07);
  in-sample also worse; agents lean passive. On synthetic data it learns
  (rising: optimum; oscillating: beats every fixed strategy with "window").
- Imported data: bitfinex BTC/USD 2026-11-01..10 (Tardis trial, key in the
  Keychain). App: Data panel (market periods), Settings (model brings and
  locks its settings), Jobs panel/queue, Evaluation verdict (overlap-aware
  CIs), Episode replay with navigation + "Agent's view", Runs.

## Next steps (suggested order)

1. Long training on Bitfinex: 30,000 episodes (≈10 min each), sell, with and
   without exponential smoothing (window 10) — is it "too little training"?
2. Algorithm option: Double DQN or QR-DQN (sb3-contrib) vs DQN on the same
   setup — is it DQN overestimation of passive actions?
3. Several seeds for whatever looks promising; smoothing default from a
   multi-seed comparison on the noisy synthetic market.
4. Optional: in-sample evaluation in the app (evaluate on the training period
   too, as a second episode set in the replay).
5. Then the live collector (ccxt Bitfinex), trade backfill, tick rounding,
   paper trading (see `docs/DESIGN_MARKET_DATA.md`).

## How to run

```bash
source venv/bin/activate            # Python 3.15 venv; TensorFlow is optional ([keras] extra)
python -m ctc_app                   # desktop app
python -m pytest ctc_app/tests      # tests
python -m ctc_app.market.tardis --from 2026-11-01 --to 2026-11-10   # Tardis import (resumable)
python agent_sb3.py                 # legacy script, still works
```

Caches: legacy `.tsv` books in `/tmp/ctc-executioner` (diskcache); market
replays in `data/market/<venue>/<PAIR>/cache/`. Runs in `runs/` (git-ignored).

## Architecture

```
ctc_app/
  core/                 headless engine, no Qt imports
    config.py           RunConfig (strategy/data/env/train/eval/paper), help text per field; DataConfig.source
                        files|market|synthetic (the UI offers market|synthetic), train_keys()/test_keys();
                        upgrade_defaults() for restored app settings
    datasets.py         .tsv books and market keys "market:venue|symbol|start|end|ms|depth" → load_book,
                        episode start sampling (valid windows only for market data), display_name
    episodes.py         env factory (make_env), baselines (FixedLevelPolicy, RandomPolicy, market now),
                        plain-words strategy names, episode records, EpisodeRecorder
    engine.py           train() / evaluate(), events via emit()
    stats.py            summaries, paired comparisons, overlap-aware 95% CI (kernel over start times)
    runs.py             run folders (config.json, train_episodes.jsonl, eval.json, model.zip, log.txt, job.json)
    worker.py, jobs.py  job processes, queue (max parallel), stop/force stop, orphan detection
    compat.py           can a saved model be used with the current settings (errors/warnings)
  market/
    storage.py          data/market layout + Tardis-compatible Parquet schema (book, trades)
    tardis.py           streamed, resumable Tardis import
    replay.py           streaming replay → memory-mapped resampled top-N arrays + validity mask + trades
    book.py             ArrayOrderbook: env/MatchEngine/feature interface over the replay cache
    secrets.py          API keys from env vars or the macOS Keychain
  ui/                   main_window (pages Run | Runs | Data, Jobs/Log dock, job events), pipeline (the four
                        cards, Plan, paper_job_config), cards (Card, CardStack, Disclosure), settings_panel
                        (Settings: the editors, generated from the config dataclasses), data_source (market /
                        synthetic selection shared by the cards), data_page (library, live collection),
                        training/evaluation/replay/paper/runs views, orders_table, jobs_panel, common
  tests/                test_core (simulator, stats, impact, clock, buy/sell), test_jobs, test_market,
                        test_paper, test_ui (the pipeline; offscreen, isolated)
ctc_executioner/        Orderbook (array-free legacy book), MatchEngine (fill models, impact), Action
gym_ctc_executioner/    ExecutionEnv: priceAnchor, levelUnit, rewardMode, fillModel, marketImpact,
                        episode clock; legacy defaults keep the original behaviour for old scripts
```

Episode record = plain dict (`episodes.build_record`): start index/time,
bid/ask/mid/anchor at start, every step (t, inventory, level, order type,
price, index range, fills with timestamps, reward), quantity executed, average
price, `quality` ($/BTC vs arrival mid, + = better), `quality_bps`,
`env_return`.

## Simulator facts that matter for judging results

- **Price levels** (app: `level_unit = bps`, `ANCHOR_OWN_SIDE`): relative to
  the best price of the order's own side; one level = 1 bps of that price.
  **Negative = passive** (sell above the ask, buy below the bid), **positive
  = aggressive**. Strategy names are in words ("Sell 10 bps above ask, then
  market (passive)"); level numbers in settings/charts/step table carry
  "passive"/"aggr.". Legacy scripts keep `ANCHOR_ASK` + $0.10 levels.
- **Default ranges for today's market** (Bitfinex Nov 2026: spread 0.8 bps,
  100 s mid move median 3 / p90 11 bps, 0.3 BTC in the top 10 bid levels):
  levels −10..+10 (21 actions); baselines −10, −5, −2, 0, +2, +5. Passive
  beyond ~5 bps leaves >90% to the final market order at a 100 s horizon.
- **Fill model** `realistic` (default): book prices only in the state the
  order is placed; resting orders fill at their limit price. `original`
  overstates passive strategies (2018 data: by $2.5–5/BTC).
- **Market impact** `episode` (default): liquidity we took stays used for
  the rest of the episode (also for the final market order); `step`
  (per decision) and `none` (no impact) are switches. On Bitfinex the best
  baseline's edge over the market order: 1.23 (none) → 1.13 (step) → 0.96
  bps (episode).
- **Reward** `shortfall` (default): rewards sum to execution quality. The
  original reward double-counted early fills and taught the agent to wait.
- **Episode clock:** decisions use the book as of start + elapsed time;
  matching runs until the next decision.
- No queue position model yet (L3 data from Bitfinex would allow one); the
  recorded book cannot react to our orders. Backtests stay optimistic.
- Statistics: overlapping episodes → kernel CI over start times; df =
  independent windows (capped at the episode count). Compare with the
  **best** baseline, not the market order.
- Legacy 2018 `.tsv` files: trade timestamps lag book events by exactly
  3600 s (`Orderbook.TRADE_TS_OFFSET`), intentional.

## Testing the UI without touching the user's data

Drive the app offscreen with **both** overrides, otherwise it reads and
writes the user's real settings (`~/Library/Preferences/com.ctc-executioner.app.plist`)
and creates runs in the project's `runs/`:

```bash
CTC_APP_SETTINGS=/tmp/x/settings.ini CTC_APP_RUNS=/tmp/x/runs QT_QPA_PLATFORM=offscreen python <driver>.py
```

(`QSettings.setDefaultFormat` does NOT redirect `QSettings(org, app)`.) `CTC_MARKET_DATA` redirects
`data/market`. Note that `runs.list_runs`, `Run.create` and `JobManager` bind `RUNS_DIR` when
they are imported, so in a process that already imported them (pytest) the env var is too late:
`ctc_app/tests/test_ui.py` patches `list_runs.__defaults__` and `storage.ROOT` instead, and replaces
`jobs.submit`, so no job ever starts.
Never delete run folders by pattern in the project's `runs/`.

## Open ideas / known issues

- **Model compatibility:** implemented as a check (`core/compat.py`, model
  chooser ✔/⚠/✖). Missing: a simulator version stamp in saved runs, so
  models trained before a simulator change are flagged (today: only via
  missing config keys mapped to legacy defaults).
- **More general agent interface:** bps actions are done. Inventory as a
  fraction of the order was discussed; the user decided to keep the current
  interface for now (time left stays in seconds).
- **Single "Evaluate…" dialog** replacing "Evaluate baselines": choose
  baselines only or a run's model; data from the panels, env from the model.
- **Main numbers in $/BTC:** verdict and table lead with $/BTC; bps would
  read better on today's prices (bps column and replay header have it).
- **Gymnasium checker warnings** on `env.reset()` (observation float64 vs
  declared float32, values outside the declared Box bounds): pre-existing,
  harmless for training, worth fixing in `ExecutionEnv`.
- `Action.getQtyNotExecuted` / `isFilled` still have the double-count bug for
  the legacy scripts; the env no longer uses them.
- Limit prices are not rounded to the venue tick (Bitfinex: 5 significant
  digits).

## Log

### 2026-12-25 — Incomplete model file crashed paper trading; Runs page renamed History

- **Bug** (user, starting a paper trade): `TypeError: 'NoneType' object is not subscriptable` in
  `compat.check_model`. Cause: `runs/20261210-154824-run/model.zip` was not a model. A job that was stopped
  while saving left a truncated archive; Python's zipfile then read the *inner* zip at the end of the
  file (the optimizer state) and found no `data` entry. That run had one training episode, so nothing is
  lost. The restored settings had selected it, and the new Model card listed it.
- **Fix**: `compat.model_file_problem(path)` (cheap, reads only the archive directory: needs `data` and
  `policy.pth`); `check_model` returns it as an error; the Model card does not offer such models; the
  History page's Model column says "incomplete"; `MainWindow._model_fits` turns any unexpected failure
  into a message. Saving is atomic now (`engine.train` writes `model.partial.zip`, then `os.replace`), so a
  killed job cannot leave a half-written `model.zip` again. 4 tests added (94 pass), one of them trains a
  tiny real model and checks that it passes the completeness check and leaves no partial file.
- Renamed the second page **Runs → History** (labels, README, this file). Class/file names
  (`RunsView`, `runs_view.py`) and the `runs/` folder are unchanged.

### 2026-12-24 — UI restructured as a pipeline (branch `ui-pipeline`)

User: the UI had become convoluted (Data / Settings / Paper setup tabs, six result tabs, four toolbar
buttons); wanted it to follow the flow strategy → model → training (optional) → evaluation (optional,
market data or paper). Decisions (user): data management separate from data selection; the trade
definition is part of the model; strategy only picks execution | market making (future); the model list
is filtered, not marked; the saved runs get a view of their own (History); keep Jobs/Log as they were; keep live trading in
mind; the 2018 `.tsv` files need not be selectable.

- **Pages**: Run (pipeline left, results of the shown job right), History (the saved runs), Data. Jobs and Log share the
  bottom dock. The setup dock and the toolbar are gone; Ctrl+R runs, Ctrl+. stops.
- **Pipeline** (`ui/pipeline.py`): cards 1 Strategy, 2 Model (select existing | configure new | baselines
  only; the trade, agent, and collapsed price levels / what the agent sees / simulator assumptions),
  3 Training and 4 Evaluation (both optional; market data | paper). One Run button; `Plan.label()` says
  what it does. A new model forces training on, baselines force it off. Paper after training is queued
  when the training job has finished (`MainWindow._chains`, only if it finished, not when stopped).
  `Settings` (`settings_panel.py`) is now non-visual: the editors are created once and laid out by
  `section()`; test_ui checks that every editor is placed exactly once (`PLACED`).
- **Data**: `DataSource` owns the market / synthetic editors; its box moves to the Evaluation card while
  training is off. The Data page is the library (venues, pairs, available periods, size on disk,
  collector status), live collection and the Tardis command (importing is still a CLI).
- **History** page (`runs_view.py`): *Use settings*, *Evaluate model*, *Paper trade model* now set the pipeline up and
  switch to the Run page; they no longer queue a job themselves.
- `RunConfig.strategy` (default "execution") is new; models are listed only if they match it and the
  current `SIM_VERSION`. Models are matched by absolute path (saved configs hold relative ones).
- Removed: `data_panel.py`, `market_page.py`, `paper_setup.py` (the paper trade settings are now the
  Model card's trade plus the Evaluation card's paper page; `PaperConfig.side/…` are only filled in for
  the record). The `.tsv` source is no longer offered; `DataConfig.source == "files"` shows as market data.
- **Fixed on the way**: *Suggest split* used wall-clock time, so with a gap in the data (Nov 1–10, then
  Dec 3) it proposed training on mostly empty time and a test period with an hour of data. It now cuts at
  70 % of the available hours.
- Verified: 90 tests pass (21 new in `test_ui.py`); offscreen drives of every card and mode against the
  real data folder with isolated settings/runs; the real saved config (older format, relative model path)
  restores to the same model. Real jobs started from the Run button (offscreen, isolated runs): Train +
  Evaluate (40 episodes, synthetic), Evaluate the model it produced, Evaluate baselines, and Train + Paper
  trade (the paper job was queued by itself when the training had finished; one execution on the live
  Bitfinex book, 9 strategies). **Not tried by a person in the window**: clicking through it, Stop on a
  running job, Repeat mode. The unit tests stub `jobs.submit`.
- **Pitfall found while verifying** (Python 3.15.2 + PySide6 6.12.0): in any process that has imported
  PySide6, asyncio's name lookups fail with `'lazy_import' object is not callable`, so the ccxt feed of a
  paper job logs "book/trade stream error … retrying" forever. The app's job processes are fine because
  multiprocessing does not re-import a package's `__main__` (`python -m ctc_app`) and `ctc_app/core` imports
  no Qt. Keep it that way: no PySide6 import in `ctc_app.core`, and a driver script that spawns jobs must
  import PySide6 inside `main()` (spawned children re-import the script), under `if __name__ == "__main__"`.
- Open: the right-hand tabs show the shown job only; no pipeline-level "what will this cost" estimate;
  market making is a disabled choice only; live trading would be a third Evaluation source.

### 2026-12-09 — Paper trading as a job (setup like training)

User feedback: charts good, starting was unintuitive; should work like
training. Agreed flow (user confirmed all points):
- Setup panel → new tab **Paper** (`ui/paper_setup.py`): model (runs with a
  model of the current SIM_VERSION, or "None (baselines only)"), "Baselines
  trade alongside", trade (side, quantity, within, decide every; locked to
  the model's training values when a model is chosen, free without one),
  When: **Once, right away** (one execution, then the job ends) or **Repeat
  every N min**. Market/pair: own editable venue + pair fields in the Paper
  tab (PaperConfig.venue/symbol; empty → default from
  `MarketDataPage.live_pair()`); a note shows when a model was trained on
  another market (2026-12-09, user asked to pick the pair in the tab).
- `config.PaperConfig` (venue, symbol, model, mode, every_min, baselines, side, inventory,
  horizon, step_seconds) is part of RunConfig (saved with runs and restored).
- Toolbar **▶ Paper trade** → `MainWindow.start_paper` → job kind `PAPER`
  (`worker.py`) → `paper.run_job` (feed + session in the job process; emits
  `paper_view` every 0.5 s, `paper_episode` with the result after each
  execution). JobEntry keeps `paper_view`, `paper_done`, `eval_result`.
- Paper trading tab (`ui/paper_view.py`) is display-only for the shown job
  (charts + table, agent first; "Open results" → Evaluation tab).
- Old in-app session (`paper_launch.start`, PaperHandle) removed; the CLI
  (`python -m ctc_app.core.paper_launch --run … --once` or
  `--baselines-only --side BUY --quantity 0.5`) runs `paper.run_job`.
- Verified: offscreen app drive (isolated settings/runs/data), model
  20261203-020112-run (QR-DQN, buy 1 BTC / 100 s), Once: job finished after
  1/1 execution in 2:12, results in Evaluation. 68 tests pass.
- Orders tables (2026-12-09, user: "see the orders placed, maybe in a
  table"): `ui/orders_table.py` (OrdersTable + order_rows/episode_rows; one
  row per decision step from the record's step infos: placed UTC, market or
  limit level, price, quantity left, filled, avg fill, status
  filled/partial/unfilled/open; strategy filter). Evaluation tab: below the
  episodes, shows the selected episode (selection kept across reloads).
  Paper trading tab: next to the strategy table, newest step first; the
  session state now has `episode.steps` (per strategy, incl. market now),
  `orders[*].i/placed`, and `last_episode` (kept after an execution ends, so
  charts and orders stay until the next one; fixes the earlier "charts
  clear" issue). Verified live (bitfinex, Once, 2:12) + test
  `test_last_execution_keeps_its_orders_for_the_table`; 69 tests pass.
- Small thing noticed: toolbar "Model: new" label is about training.

### 2026-12-08 — Paper trading, first version (live book + agent orders)

Decision (user): build paper trading on its own, exchange paper modes set
aside. Defaults taken for the open design decisions: shadow baselines on, a
new episode every 5 min (setting), fills with the backtest rule (A). The
trade-based rule (B) and the collector live stream are **not built yet**; the
app connects to the exchange itself (second WebSocket next to the collector).
- `market/live_book.py`: `LiveOrderbook` (ArrayOrderbook interface, grows by
  appending samples, thread-safe `view()`), `LiveFeed` (MarketDataSource →
  latest book → one sample per interval; runs in a background thread; stale
  feed → invalid samples; `fetch_depth` for venues with fixed depths).
- `core/paper.py`: `PaperSession`: per episode the agent and all baselines run
  in lockstep on the same live start; at each decision the order is chosen,
  then the session waits until the step's time has passed on the live book and
  calls `env.step` (same env + match engine as backtests). Episodes with gaps
  in the live book are discarded. Results via `engine.make_result` (factored
  out of `evaluate`), saved to eval.json → opens in the Evaluation tab.
- `core/paper_launch.py`: `start(run, venue, symbol, every_s, with_agent)`;
  CLI `python -m ctc_app.core.paper_launch --run runs/<run> --every 300`.
  Writes a new run folder `paper-<name>` (config, eval.json, paper.json). Needs
  a run with a model of the current SIM_VERSION (check_model).
- `ui/paper_view.py`: tab "Paper trading": run/venue/pair/interval, live depth
  chart (cumulative size by bps from mid) with every strategy's order price
  (agent bold), mid price with the agent's order and fills, table of orders,
  fills and results so far, "Open results".
- `ctc_app/__init__.py`: resolves `concurrent.futures.ThreadPoolExecutor`
  before Qt is imported (Python 3.15 lazy import breaks asyncio in the app
  otherwise: "'lazy_import' object is not callable").
- Tests: `tests/test_paper.py` (live book interface; session on a simulated
  fast feed). Live check: Bitfinex BTC/USD, QR-DQN run 20261203-020112-run:
  full episode in ~2.5 min, agent + 5 baselines + market order, saved.
- Not done: replay of paper episodes (the live book is not persisted with the
  run; the collector's recording has it), collector live stream hub, rule B
  fills, sim-vs-live comparison, running sessions detached from the app (a
  session ends when the app closes). A paper session needs the app/CLI open.
- First live numbers are single episodes only: no conclusions.

### 2026-12-04 — Paper trading designed (not started)

- Design added to `docs/DESIGN_MARKET_DATA.md` ("Paper trading"): collector as
  hub with a local live stream, paper sessions = backtest loop in real time
  with shadow baselines, PaperBroker with trade-based fills for resting
  orders, sim-vs-live comparison on the recorded episodes, later a ccxt
  broker. User asked not to start implementing yet; three open decisions are
  listed in the design doc.
- Also still open from earlier: chart changes in the Training tab (ε and loss
  in separate charts, an "expected − actual" gap line, reading guide) — the
  user had not confirmed them.

### 2026-12-04 — Live Bitfinex collection (adapter pattern)

- `ctc_app/venues/`: `base.py` (MarketDataSource, Broker interface (not yet
  implemented), BookState, Trade, Instrument), `ccxt_venue.py`
  (`CcxtMarketDataSource` for every ccxt.pro venue + `VENUE_PROFILES` for
  quirks, e.g. Bitfinex depths 25/100), `__init__.get_source(venue)` with an
  `ADAPTERS` registry for non-ccxt adapters. Bitfinex books have no exchange
  timestamp (local time is used); first trade batch repeats recent trades
  (deduplicated by id).
- `ctc_app/market/collector.py` (`python -m ctc_app.market.collector`):
  BookDiffer (state → changed levels, removals as 0), snapshots at start,
  every 60 s and after reconnects, chunk files `<HH>_<MMSS>.parquet` written
  atomically every flush (60 s), status.json + collector.json (pid), backoff
  reconnects, SIGTERM/Ctrl+C stop with a final flush.
- **Replay fix** (cache version 2): a snapshot with a new timestamp always
  replaces the book (back-to-back snapshots left stale levels before), and a
  finished snapshot is a valid book (samples after a snapshot were invalid
  until the next update). `replay.coverage` dedups hours (chunks).
- `collector_control.py`: start (detached process, survives the app),
  running_pid (pid file + psutil cmdline check), stop (SIGTERM), describe.
  Data panel → Market data → "Live collection" (venue, pair, depth from the
  profile, Start/Stop, status every 2 s); periods follow the data when they
  lie outside it; suggested split rounds to minutes.
- Tests `ctc_app/tests/test_collector.py`: fake adapter → collector → replay
  reproduces the books exactly (size changes, new levels, levels leaving the
  depth, removed best ask, simulated disconnect) + trades. 65 tests pass.
- Live: 3 min Bitfinex BTC/USD (2026-12-03 23:06–23:09 UTC, kept in
  data/market): 2,848 book updates (~16/s), 138 trades, 0 reconnects;
  replay 165/165 samples valid, spread median 4.3 bps (Nov: 0.8).
- Known limit: "Available" is per whole hour (hour of the chunk files).

### 2026-12-03 — Tuning study 2 (bps reward) and new defaults

- 36 runs (synthetic Oscillating, 6,000 episodes, seeds 0/1, lr {1e-3, 5e-4,
  1e-4} × target update {250, 500}); best per algorithm (agent − best fixed,
  bps): DQN 1e-3/250 +3.16 / +2.44; Double DQN 1e-3/500 +2.59 / +2.43; QR-DQN
  1e-3/500 +2.94 / +3.33. lr 1e-4 never learned. Expected vs actual return
  once ε = 0.05: DQN overestimates strongly (~+7 expected vs 0..+3 actual);
  Double DQN and QR-DQN much better calibrated (gaps ~1 bps).
- Same configuration differs between studies (e.g. DQN 5e-4/500 seed 0:
  −0.30 before, +2.67 now): MPS is not bit-reproducible → judge by patterns
  over seeds.
- Defaults: `ALGORITHM_DEFAULTS` as above; **default algorithm QR-DQN**,
  learning rate 1e-3, target update 500, 50 quantiles. Settings tab button
  "Algorithm defaults" applies the tuned values for the selected algorithm.

### 2026-12-03 — First agent on par with the best fixed strategy (QR-DQN, buy)

- User's run `runs/20261203-013338-run`: QR-DQN, BUY, sim v4 (bps reward),
  10,000 episodes, train 1–7 Nov, test 8–10 Nov, window features. App
  evaluation (200 episodes, user's baselines 0/−5/−10 only): agent best,
  +9.86 ±2.46 $/BTC vs market (88% of episodes), vs "at the bid" +0.21 bps n.s.
- Re-evaluated from a script with all baselines (−10, −5, −2, 0, +2, +5),
  500 episodes: agent −1.82 ±0.23 bps, **rank 1**, best fixed "Buy 2 bps above
  bid" −1.96 ±0.12 → **+0.14 ±0.18 bps, not significant** (better 45 % /
  worse 40 %); vs market +1.28 ±0.23 significant. Only 2 % left to the final
  market order: it learned that aggressive is right here (earlier agents
  drifted passive and were significantly worse even in-sample).
- The user's saved baseline list (0, −5, −10) is customised, so the default
  upgrade did not add the aggressive baselines; told the user to add 2, 5.

### 2026-12-03 — Reward in bps (sim v4); expected vs actual return in training

- User saw the QR-DQN loss rise after ~2.5k episodes (Bitfinex run
  `runs/20261203-012330-run`, train only). Its log: loss 147 (ep 2–3k) → 251
  (7–8k) → 199 (9–10k) while quality improved −3.6 → −3.0/−3.2 bps; the rise
  coincides with ε falling (policy/data shift), not divergence. But rewards were
  in $, ~7× larger at $74k than on the $10k synthetic market → tuned learning
  rates do not transfer.
- **Reward in bps** (env `rewardUnit="bps"`, app default; `SIM_VERSION = 4`):
  shortfall / arrival × 1e4. Episode return = quality in bps. Mirror test
  compares rewards in $ (bps refer to each book's own price).
- **Expected return**: `engine.expected_return(model, obs)` = max over actions
  of Q (QR-DQN: mean over quantiles) at the episode start, recorded as
  `q_estimate`; the training chart "Episode return: actual vs expected by the
  network" plots both rolling means. Quick check (synthetic oscillating, 2,000
  episodes): DQN expected +1.82 vs actual −1.41, QR-DQN +1.53 vs −1.65 (part of
  the gap is exploration).
- Tuning study 2 running: lr {1e-3, 5e-4, 1e-4} × target update {250, 500} ×
  3 algorithms × 2 seeds, 6,000 episodes, synthetic oscillating, also records
  expected vs actual return once ε = 0.05 (scratch `tune2.py`).

### 2026-12-03 — Per-algorithm training defaults (mechanism; values from a tuning study)

- `config.ALGORITHM_DEFAULTS` {algorithm: {setting: value}}; choosing an
  algorithm in Settings → Training (new model only, i.e. not locked) applies
  them to the training settings (`SettingsPanel._algorithm_chosen`); the user
  can still edit them. New `TrainConfig.n_quantiles` (QR-DQN, default 50;
  locked with a model, compat error on mismatch; passed via policy_kwargs).
- Tuning study (synthetic Oscillating, 6,000 episodes, 300 eval, scratch
  `tune.py`, 24 runs in ~15 min, 2 in parallel): learning rate {5e-4, 1e-4} ×
  target update {500, 2000} × seeds {0, 1}. Agent minus best fixed (bps):
  | algorithm | 5e-4/500 | 5e-4/2000 | 1e-4/500 | 1e-4/2000 |
  |---|---|---|---|---|
  | DQN | −0.30 / +0.62 | −2.70 / −2.58 | −3.01 / −3.01 | −3.01 / −2.95 |
  | Double DQN | −2.46 / +2.40 | −0.56 / −2.82 | −2.99 / −3.00 | −3.01 / −3.01 |
  | QR-DQN (50 quantiles) | **+2.86 / +2.18** | −2.31 / −1.14 | −1.14 / −3.01 | −3.01 / −3.01 |
  → defaults 5e-4 / 500 for all (as before); QR-DQN is the only algorithm that
  beat every fixed strategy with both seeds. −3.0 ≈ "always one level, never
  learned". Best values at the grid edge (faster untested). Default algorithm
  still DQN (QR-DQN recommended to the user).

### 2026-12-03 — Learning algorithm choice: DQN, Double DQN, QR-DQN

- `ctc_app/core/algorithms.py`: `ALGORITHMS` {name: (model class, policy
  class)}; `DoubleDQN(DQN)` overrides `train` (SB3 2.9 code) with
  `next_q_values` = target network's value of the online network's argmax;
  QR-DQN from `sb3-contrib` 2.9.2 (added to requirements/pyproject).
- `TrainConfig.algorithm` (default DQN), locked with a selected model,
  `compat` errors on a mismatch, engine creates/loads the right class.
- Agent label is now "Agent" (`episodes.AGENT`); evaluation results carry
  `algorithm`; old results with "Agent (DQN)" are renamed on load
  (`runs._rename_legacy_agent`). Verdict says "the agent (QR-DQN) …", Runs list
  has an Algorithm column. `tools/sanity.py` uses `AGENT`.
- Tests `ctc_app/tests/test_algorithms.py`: Double DQN target vs DQN with
  stub networks, each algorithm trains/saves/loads/evaluates, mismatch
  refused, legacy results load. 62 tests pass.
- Not yet compared on any market (sanity oscillating or Bitfinex).

### 2026-12-03 — Synthetic markets in the app; was anything learned?

- Analysis of the last Bitfinex study (v3): **no evidence of learning**. Agent
  vs random levels: test +0.36 / −0.19 / +0.30 / −0.02 bps, in-sample −0.24 /
  −0.64 / +0.51 / −0.15; training quality flat once ε = 0.05 (last vs first 500
  of ~1,050 episodes: −0.08 / +0.13 / +0.01 / −0.30, ±0.6); different seeds
  settle on different passive levels. Suggested next check: is anything in
  the agent's view predictive of the next 100 s on Bitfinex at all?
- New data source **Synthetic market (for testing)**
  (`ctc_app/market/synthetic.py`, `ui/synthetic_page.py`): mid = $10k × (1 +
  1e-4 × (trend·t/100 + amplitude·sin(2πt/period) + noise)), 50 levels per
  side, $0.10 ticks, 0.1 BTC each, one-tick spread; written in the replay
  cache format (ArrayOrderbook) under `data/market/synthetic/`. Presets with
  the expected answer: Rising, Falling, Oscillating, Noisy oscillating.
  `DataConfig.syn_*` settings; keys `synthetic:trend|amp|period|noise|seed|
  start_s|hours`; test part continues the path after train + 1234 s.
- "Evaluate model" (Runs) copies the synthetic settings too, so a model
  trained on Bitfinex can be tested on a synthetic market (⚠ "Trained on
  market data, the settings use a synthetic market"; fixed source labels in
  `compat`). Verified offscreen.
- `tools/sanity.py` now uses the same generator (`source = "synthetic"`).
  Rerun (10,000 episodes, defaults): rising PASS (+4.21 = best fixed),
  oscillating PASS **+1.77 ±1.05 bps vs best fixed, significant** (training
  −0.57 → +0.87, several levels by phase).
- Testing note: drive scripts must be files, not stdin (`python -`): spawned
  job processes re-import the main script and exit with code 1 otherwise.
- 56 tests pass.

### 2026-12-02 — Episode navigation in the replay

- Replay shows one episode at a time; user asked why. Added a navigation bar:
  ◀ Previous / episode number of N (+ original episode #) / Next ▶ (⌘← ⌘→)
  and an order: time, agent worst/best first, agent vs best fixed strategy
  worst/best first (evaluation), worst/best first (training).
  `ReplayView.set_episodes(episodes, index, kind, best, note, source)`;
  `EvaluationView.episodeRequested` now emits the episode index; main window
  `_replay_evaluation` / `_replay_training`.
- Verified offscreen (sorting order, typing a number, buttons). 55 tests pass.

### 2026-12-02 — Bitfinex study with "window" features (sim v3)

- Same 4 runs, current defaults (window, mps, batch 128 / every 4 steps,
  3000 episodes): 55 s training per run (was 174 s).
- Agent vs best fixed strategy (test, bps): A −0.53 n.s., B −1.08 sig., C buy
  −0.51 sig., D −0.82 sig.; in-sample all significantly worse; 48–74% left
  to the final market order; training curves flat. No improvement over v1/v2
  on real data, although "window" fixed the synthetic oscillating market.
- Reading: on real data the predictable part over a 100 s horizon is small
  against the noise; the synthetic oscillation already needed ~10,000
  episodes with a clean signal, 3,000 is far too few here. The agents also
  keep leaning passive while the best fixed strategy is 2 bps aggressive
  (possible DQN overestimation of rarely successful passive actions).
- Candidates: much longer training (30–100k episodes, now 10–30 min), several
  seeds, smoothing, Double DQN / QR-DQN (sb3-contrib), lower-variance reward.

### 2026-12-02 — "Agent's view" in the episode replay

- Replay: new panel next to "Remaining inventory": the book features the
  agent received at the step selected in the step table (computed with the
  run's `features` / `smoothing` / lookback / book levels via
  `features.book_features`; runs with sim_version < 3 shown as "state"), best
  ask/bid bold, deeper levels faint, plus the order price of that step in the
  same units (bps from the current best ask). `ReplayView.set_config(run
  config)` is called by `show_job` / `open_run`.
- Verified offscreen on a Bitfinex run (exponential 10): with smoothing the
  current best ask is not exactly 0 (the agent sees the smoothed value).

### 2026-12-02 — Feature representations and filters (sim v3)

- `ctc_executioner/features.py`: `book_features(orderbook, index, lookback, qty,
  levels, representation, smoothing, window)` on top of the raw (un-
  normalised) `getBidAskFeatures`, for both order books. Representations:
  `window` (default; all states in bps from the current best ask) and
  `state` (each state from its own best ask, = sim v2). Causal filters:
  `none`, `moving average`, `exponential` (span N); missing levels (size 0)
  excluded and kept 0. `history()` = lookback + filter warm-up; episode starts
  (env `getRandomState`, `EnvConfig.history()` in sampling) leave room for it.
- Settings `EnvConfig.features`, `smoothing`, `smoothing_window`; locked with a
  selected model (`FIXED_BY_MODEL`); `compat.INPUTS` makes differences errors.
  `SIM_VERSION = 3`.
- Tests `ctc_app/tests/test_features.py`: state == previous bps features (both
  books), window shows movement, moving average = mean of last N, **causality**
  (changing later states never changes features, all combinations), missing
  levels, episode starts ≥ history. 55 tests pass.
- `tools/sanity.py`: rising / oscillating / noisy synthetic markets, PASS/FAIL.
- Verification (10,000 episodes, one seed each, bps vs mid):
  window/none: rising PASS (+4.21 = best fixed), oscillating PASS (+0.44 vs
  −0.50), noisy FAIL (+0.94 vs +1.74 passive 5 bps). state/none noisy: −0.26,
  one level only. window + moving average 10 noisy: +0.98 vs +1.79 FAIL.
  window + exponential 10 noisy: +2.16 vs +2.06 PASS (+0.10 ±1.57, n.s.).
  → "window" clearly beats "state". Smoothing: EMA looked best, MA did not
  help; single seeds and ±1.5 bps CIs make the filter comparison
  inconclusive (needs several seeds). "Best fixed" differs slightly between
  runs because the filter warm-up shifts the sampled episodes (comparisons
  within a run are paired).

### 2026-12-02 — Sanity test: the agent cannot see price movement

- Synthetic books (`Orderbook.createArtificial`, 0.1 BTC per $0.10 level,
  $10k): 3 h train, 1 h later for test, defaults (mps, 3000 episodes, ~20 s).
  - **Rising** (+5 bps / 100 s, optimum fixed and state-independent): agent
    learns it (level −6, = best fixed +4.21 bps test, +4.38 train). The DQN,
    reward and simulator machinery works.
  - **Oscillating** (±10 bps, 400 s cycle, optimum depends on the phase):
    agent fails (−3.56 vs market −0.50; always level −1), also with 10,000
    episodes (−3.56, training curve falls).
  - Same oscillating test with prices of the whole lookback window relative
    to the **current** best ask (scratch monkeypatch, not in the app): 3000
    episodes still weak but state-dependent; **10,000 episodes +0.44 bps, best
    of all strategies** (+0.94 ±1.25 vs best fixed, n.s.), training curve
    rising.
- **Diagnosis:** `getBidAskFeatures` normalises every state by its *own*
  best ask, which removes all price movement between states from the
  observation. The agent can only learn state-independent policies. Explains
  the real-data results (collapse to one level).
- User's plan (next): selectable feature representations and filters
  (smoothing) in the pipeline raw data → book → features. The first new
  representation should be "window-relative" (all states vs the current best
  ask). Any feature change = new SIM_VERSION and part of the locked model
  settings.

### 2026-12-02 — Study after the input fix; faster training on the M5 Max

- Same 20-min study with bps features (sim v2): still no learning. Test vs
  best baseline: A −0.60 (sig.), B −0.27 (n.s.), C buy −0.98 (sig.), D −1.08
  (sig.); in-sample all significantly worse; agents drift to passive levels
  (29–95% left to the final market order); training curves flat. → The
  problem is the learning setup (reward noise vs ~1 bps action effects,
  plain DQN overestimation, short training), not only the inputs.
- Hardware: MacBook Pro M5 Max, 6 performance + 12 efficiency cores, 69 GB,
  PyTorch MPS available (SB3 "auto" picks cpu; "mps" must be explicit).
- Observations are float32 now (MPS has no float64).
- Benchmark (Bitfinex, LSTM 128, steps/s while learning): cpu 4 threads 92,
  6 threads 83, 1 thread 118; mps batch 32 191; mps batch 256 138; cpu 1
  thread every 4 steps batch 32 381; **mps every 4 steps batch 128 390**
  (4.2×, same 32 samples per env step as before).
- New settings `TrainConfig.device` (default mps, falls back to cpu via
  `engine.resolve_device`) and `cpu_threads` (default 1). New defaults:
  batch 128, train_freq 4, LSTM 128, tau 1.0, target update 500,
  exploration 0.3, learning starts 1000, lr 5e-4, 3000 episodes.
  `upgrade_defaults()` replaces untouched old values in the restored app
  settings (verified on a copy of the user's settings; custom values kept).
- MPS training is not guaranteed bit-reproducible across runs with the same
  seed (cpu is).

### 2026-12-02 — Model brings its settings; simulator version 2 (bps price features)

- User: save the config with the model and select it together with the
  model; old models are not needed anymore.
- `config.SIM_VERSION = 2` (1 = runs without `sim_version`). Saved in every
  run's config.json; `compat.check_trained_config` refuses other versions
  ("trained with an older simulator"). Bump it whenever observations or
  action semantics change.
- Settings → Training → Model: selecting a run's model loads that run's env
  + train settings and **locks** `FIXED_BY_MODEL` (side, level unit/min/max/
  step, lookback, book levels, LSTM units); "New model" unlocks. List
  markers: ✖ only for real blockers (older simulator), else ✔; the
  selection's status line still compares with the current (unlocked)
  settings (⚠ when e.g. horizon differs).
- Continuing training now applies the current training settings
  (`engine.load_model(..., apply_training_settings=True)`: learning rate,
  buffer, learning starts, batch, tau, gamma, train freq, gradient steps,
  target update, exploration incl. the first step's ε). Replay buffer is
  still not saved.
- **Price features in bps** (sim v2): `getBidAskFeatures(price_unit="bps")`
  in Orderbook and ArrayOrderbook, env `priceFeature`, app uses "bps":
  (price / best ask − 1) × 1e4. Bitfinex: inputs now −2.9..+1.7 (std 1.5)
  instead of 0.99922..1.00052 (std 0.00017).
- Observation space declared as float64, unbounded: the Gymnasium checker
  warnings are gone. Also fixed `setLookback`/`setBookSize`, which declared a
  shape without the extra (t, i) row.
- Tests: continuing applies settings, older simulator refused, bps features
  equal between both books. 44 pass.

### 2026-12-02 — Trading performance study (20 min budget)

- 4 runs × 2,500 episodes (LSTM 128, tau 1, target update 500, exploration
  0.3, learning starts 1000, lr 5e-4), Bitfinex train 1–7 Nov / test 8–10
  Nov, eval 500 test + 300 train episodes. Script: scratch `study.py` (not in
  repo). ~10.6 episodes/s after warm-up; 3 min per run.
- Results (bps vs arrival mid; best baseline "2 bps aggressive"):
  | run | test agent | vs best (test) | train vs best | test mkt share | policy |
  |---|---|---|---|---|---|
  | A sell seed 0 | −2.66 ±0.69 | −0.35 ±0.61 n.s. | −0.57 ±0.56 sig. worse | 16% | 81% level −6 |
  | B sell seed 1 | −3.16 ±0.62 | −0.86 ±0.53 sig. worse | −1.08 sig. worse | 75% | 100% level −2 |
  | C buy seed 0 | −2.11 ±0.46 | −0.15 ±0.43 n.s. | −0.24 n.s. | 9% | 64% level −2 |
  | D sell step 2 | −3.35 ±0.75 | −1.05 ±0.67 sig. worse | −1.01 sig. worse | 98% | 100% level −8 |
  No run beats the best baseline, not even in-sample; training quality does
  not improve; policies collapse to (mostly) one fixed level; seeds differ a
  lot → the agent is not learning a state-dependent policy.
- **Likely main cause:** price features are `price / best ask` ≈ 1.0 ± 0.0002
  (std 0.00017 on Bitfinex) → numerically invisible to the network. Fix
  idea: express prices as bps from the best ask ((p / ask − 1) × 1e4) and
  sizes on a stable scale. Other factors: reward noise from price drift
  (≫ the ~1 bps differences between actions), short training.
- Also found: continuing training ignores the current training settings
  (learning rate etc. come from the saved model; verified); the replay buffer
  is not saved (each continuation refills ~learning_starts steps).

### 2026-12-01 — Citation (on master)

- master has commit `c090c38 Citation`: `CITATION.cff` (software entry +
  `preferred-citation` = the 2018 TU Delft Master's thesis; validated with
  cffconvert against CFF 1.2.0) and a README "Academic Citation Notice" with
  BibTeX. Not yet in `ui` (merge master into ui, or it arrives when ui is
  merged). The BibTeX `url` is still `https://tudelft.nl` until the user
  provides the thesis repository link.

### 2026-12-01 — Strategy names in words, passive baselines by default

- User's intended strategy ("buy 10 cheaper / sell 10 higher, else market")
  is the **passive** one = level −10; the default baselines were all at the
  touch or aggressive, and "+" in names (price direction) vs "+" in levels
  (aggressiveness) was confusing.
- `episodes.limit_policy_name` now names strategies in words: "Sell 10 bps
  above ask, then market (passive)", "Buy at the bid, then market", "Buy 5
  bps above bid, then market (aggressive)"; `ui.common.short_name` → "10 bps
  passive" / "at bid" / "5 bps aggr.". Level settings, chart axis and step
  table say passive/aggressive. Default baselines: −10, −5, −2, 0, 2, 5.
  (Old runs keep their old names in eval.json.)
- `RunConfig.upgrade_defaults()` (called when the app restores its settings,
  not for saved runs): an untouched old default baseline list ([0, 5, 10] or
  [0, 2, 5]) becomes the new default; logged in the Log tab. The user's
  saved list was [0, 5, 10] (never customised).
- Bitfinex 8–10 Nov, horizon 100 s, 400 episodes: passive 5–10 bps leaves
  92–99% to the final market order ≈ market order (−3.1 to −3.3 bps); best
  is 2 bps aggressive (sell −2.31, buy −1.90 bps vs market −3.27 / −3.07).

### 2026-12-01 — Replay showed a stale episode of another run

- User saw "Limit at ask −10 bps" in the replay while the Evaluation (a BUY
  run) correctly showed "Limit at bid +10 bps". Data was consistent; the
  replay kept the episode of an earlier SELL run (it only auto-filled while
  empty). Now `ReplayView.clear()` runs whenever the views switch to another
  job or run or a new evaluation arrives, and the header names the run.
- Confirmed the level semantics on real data: buy level +10 = bid + 10 bps
  (aggressive, crosses the spread), sell level +10 = ask − 10 bps; names
  show the price direction, level numbers show aggressiveness.

### 2026-12-01 — Model choice: new vs. continue, with compatibility check

- User hit `ValueError: Action spaces do not match: Discrete(101) != Discrete(21)`:
  "Continue from model" still pointed at an old model (10 episodes, 2018
  file, $ levels −50..50, 1 s). User asked to make "new vs. existing model"
  clearer.
- `ctc_app/core/compat.py`: `check_model(path, cfg)` (opens the zip: action
  count, observation shape) and `check_trained_config(run_config, cfg)`
  (cheap, from the run's config.json): errors = cannot fit (levels count,
  lookback/book levels, LSTM units); warnings = different meaning (side,
  level unit/range, inventory, horizon, interval, fill model, reward, market
  impact, data source; missing keys of old runs get their old defaults).
  Engine raises a readable ValueError; the app blocks (errors) or asks
  (warnings) before queueing.
- Settings → Training → **Model** (first row): "New model (train from
  scratch)" or "✔/⚠/✖ Continue <run> (N episodes)" for every run with a
  model, plus "Other file…", with a status line. Toolbar shows "Model: new"
  / "Model: continues <run>".
- Verified offscreen with isolated settings/runs. 41 tests pass.

### 2026-12-01 — Market data in the app (Data panel)

- Data panel: "Data source" switch (Market data / Order book files).
  `ctc_app/ui/market_page.py`: venue + pair from `data/market`, available
  periods (`replay.coverage`), UTC training/test period pickers, "Suggest
  split" (first 70% train, last 30% test), book sampling interval + depth.
- Readable dataset names (`datasets.display_name`) in the episode table,
  replay header and runs list; "Evaluate model" takes source/test period/
  sampling from the panel.
- Fix: `stats.independent_windows` capped at the number of episodes (verdict
  showed "100 episodes (105 independent time windows)").
- Verified in the app offscreen (isolated settings/runs): Bitfinex BTC/USD
  found with 240 h, train 6 h / test 3 h, Train + Evaluate finished, replay
  of a real episode. 40 tests pass.
- Note: the user's saved settings still have levels −50..+50 and a 1 s
  decision interval (now interpreted in bps); suggest −10..+10 and 10 s.

### 2026-12-01 — Market impact model (episode-wide liquidity consumption)

- User decision: conservative model by default, with a switch to turn it off.
- `MatchEngine(impact=…)` / env `marketImpact` / setting `EnvConfig.market_impact`:
  `episode` (default in the app): liquidity we took stays used for the rest
  of the episode; a level counts again only with recorded volume beyond what
  we took; also applies to the final market order (`matchMarketOrderRealistic`,
  which may leave a remainder unexecuted if the visible book is used up).
  `step`: previous behaviour (per decision step). `none`: no market impact.
  Ledger lives on the `Action` (one per episode). Legacy env default: `step`.
- `QTY_EPSILON = 1e-12`: realistic matching ignores float residue (a test
  caught a 1e-16 BTC "fill").
- Tests `test_market_impact_modes` on a constant synthetic book (exact fills
  per mode). 40 tests pass.
- Bitfinex 8–10 Nov, 400 episodes: best baseline "ask − 2 bps" −2.04 (none)
  / −2.14 (step) / −2.31 (episode) bps vs mid; market order −3.27. Its edge
  over the market order shrinks 1.23 → 0.96 bps under the conservative model.

### 2026-12-01 — Market data storage, Tardis import, streaming replay (M2a, part 1)

- User answers: Tardis trial key (stored in the macOS **Keychain**, service
  `ctc-executioner`, account `tardis`; read via
  `ctc_app/market/secrets.py`, or env `TARDIS_API_KEY`; never in files),
  pair BTC/USD, data inside the project (`data/market/`, git-ignored). Hint
  from user: use streaming to keep memory low.
- Trial access: all venues incl. bitfinex/kraken, 2026-11-01 .. 2026-11-10
  (11th → HTTP 401).
- `ctc_app/market/storage.py`: layout
  `data/market/<venue>/<SYMBOL>/<book|trades>/<YYYY-MM-DD>/<HH>.parquet`,
  Tardis-compatible columns (see module docstring). Env `CTC_MARKET_DATA`
  overrides the root.
- `ctc_app/market/tardis.py` (`python -m ctc_app.market.tardis --from
  2026-11-01 --to 2026-11-10`): streamed download + chunked parse, atomic
  hourly writes, `_SOURCE.json` per finished day (resumable). Imported
  bitfinex BTC/USD 2026-11-01..10: 126 M book events, 0.9 M trades, 751 MB,
  ~4 s/day, peak RAM 350 MB.
- `ctc_app/market/replay.py`: streaming replay (only the live book in RAM)
  into memory-mapped resampled arrays (`cache/v1_<interval>ms_d<depth>_…`):
  top-N bid/ask price+size, validity mask (incomplete / crossed / stale >
  30 s), trades. Warm-up from the latest snapshot before the range (bug
  caught by the real-data test: mid-day ranges started with an empty book).
  1 day, 1 s, depth 50: 7 s, 102 MB.
- Tests `ctc_app/tests/test_market.py` (synthetic snapshots/removals/
  reconnect/crossed/stale/hour spans/warm-up + real-data comparison with a
  naive rebuild). 32 tests pass.

- `ctc_app/market/book.py` `ArrayOrderbook`: env/MatchEngine/feature
  interface over the memory-mapped cache; `episodeStarts(horizon, lookback)`
  only where lookback + horizon are valid; features verified equal to the
  original Orderbook (test).
- Price levels in **bps** (`EnvConfig.level_unit`, env `levelUnit`, default
  bps; "usd" = old $0.10): sell at ask·(1 − L·1e-4), buy at bid·(1 + L·1e-4).
  Not yet rounded to the venue tick (Bitfinex: 5 significant digits).
- Datasets: `DataConfig.source = "market"` with venue, symbol, UTC train/test
  periods, interval, depth → keys `market:venue|symbol|start|end|ms|depth`
  (`datasets.market_key`, `load_book` builds/loads the cache);
  `train_keys()` / `test_keys()` used by the engine. Validation warns on
  overlapping or reversed periods.
- Bitfinex Nov 2026 (test 8–10 Nov): spread median 0.8 bps; |mid move| over
  100 s median 3 bps, p90 11 bps; top-10 bid volume 0.32 BTC; market order
  −3.3 bps; passive beyond ask+5 bps never fills, beyond ask−5 bps crosses.
  Defaults now: levels −10..+10 bps (21 actions), baselines [0, 2, 5].
- Train + evaluate on market data works headless (200 episodes: agent not
  learned yet, 96% market share — expected).
- **Open simulator issue, now material:** liquidity is reused across decision
  steps (each step re-matches a snapshot that does not know our earlier
  fills). With 0.3 BTC in the top 10 levels and a 1 BTC order, strategies
  that repeatedly take the top levels (e.g. "ask − 2 bps") look too good.
  Needs an episode-wide consumption model (decision pending with the user).
- Dependencies added: psutil, ccxt, pyarrow. 37 tests pass.

Next: app integration (Data panel: market source, venue/symbol, coverage,
period pickers), episode-wide liquidity consumption, live collector (ccxt
Bitfinex, L2 + trades + optional raw L3, publishes events locally), trade
backfill from exchange REST, tick rounding.

### 2026-12-01 — Design for live data collection and multi-venue trading

- Design proposal in `docs/DESIGN_MARKET_DATA.md` (not implemented): ccxt
  behind own `MarketDataSource` / `Broker` interfaces, long-running
  collector writing hourly Parquet + manifest, time-range train/test split,
  resampled books, paper → testnet → live with risk limits and Keychain keys.
- Measured: ccxt 4.5.95 (installed in venv, not yet in requirements) covers
  77 WebSocket venues; live BTC books today have $0.01–0.49 spreads and
  ~200 level changes/s; the env's $0.10 price levels and 2018-calibrated
  settings do not transfer, so instrument-aware levels (ticks/bps) become a
  prerequisite.
- User decisions: ccxt; Bitfinex (preferred) and Kraken; price levels in
  bps; batch history collector; paper trading must keep recording.
- Verified: exchanges give trade history only (no order book history);
  Tardis normalized CSV (`incremental_book_L2`, `trades`) uses absolute
  level sizes like our engine and becomes our on-disk schema; Bitfinex L3
  raw book reachable via ccxt `params={"prec": "R0"}`; Bitfinex/Kraken have
  no spot testnet (M4 becomes tiny live orders); Bitfinex prices use 5
  significant digits; ccxt Bitfinex book depth only 25/100.
- Order book engine must move to arrays + resampling + gap handling before
  using collected data (design doc, "Order book engine").
- Open questions for the user at the end of the design doc.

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
