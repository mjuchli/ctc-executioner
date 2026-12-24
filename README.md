# Order placement with Reinforcement Learning 

CTC-Executioner is a tool that provides an on-demand execution/placement strategy for limit orders on crypto currency markets using Reinforcement Learning techniques. The underlying framework provides functionalities which allow to analyse order book data and derive features thereof. Those findings can then be used in order to dynamically update the decision making process of the execution strategy.

The methods being used are based on a research project (master thesis) currently proceeding at TU Delft.

## ⚖️ Academic Citation Notice

If you use this codebase, the `ctc-executioner` simulation environment, or the underlying reinforcement learning abstractions for your research, benchmarks, or publications, **you are requested to cite the original foundational thesis**.

Using this framework as a baseline or structural pipeline without proper attribution contributes to citation decay. Please include the citation block below in your work.

**BibTeX:**

```bibtex
@mastersthesis{juchli2018limit,
  author       = {Juchli, Marc},
  title        = {Limit order placement optimization with Deep Reinforcement Learning},
  school       = {Delft University of Technology},
  year         = {2018},
  type         = {Master's thesis},
  url          = {https://tudelft.nl},
  note         = {Open-source framework available at: https://github.com/mjuchli/ctc-executioner}
}
```

The same citation is provided in [`CITATION.cff`](CITATION.cff), so GitHub shows a **"Cite this repository"** button (APA and BibTeX) in the repository sidebar.

## Requirements

- **Python** 3.10 or higher (developed and tested with Python 3.15)
- macOS is the main development platform (the desktop app uses Qt and runs elsewhere too; the Tardis key lookup uses the macOS Keychain, with an environment variable as alternative)

## Installation

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Main dependencies: `stable-baselines3` (PyTorch), `gymnasium`, `PySide6` + `pyqtgraph` (desktop app),
`ccxt` (exchange access), `pyarrow` (market data storage), `psutil`, `numpy`, `pandas`.

TensorFlow/Keras are only needed for the legacy Keras agents (`agent_dqn.py`, `agent_keras_rl.py`)
and are optional, because TensorFlow has no wheels for the newest Python versions yet:

```bash
pip install -e ".[keras]"
```

## Desktop app

```bash
source venv/bin/activate
python -m ctc_app
```

The app trains an execution agent and shows, as transparently as possible, whether it beats simple strategies.

1. **Data** tab — choose the **data source**:
   - **Market data** (recommended): venue and pair from `data/market` (see [Market data](#market-data)),
     the available periods, and the **training and test periods** (UTC). *Suggest split* uses the
     first 70 % for training and the last 30 % for testing, so the agent is tested on later, unseen data.
     The book is replayed and sampled (default every 1000 ms, 50 levels); the first use of a period
     builds a cache (~7 s per day of data), later runs load instantly.
   - **Order book files** (`.tsv`, the original 2018 data in `data/events`): tick files for training and testing.
2. **Settings** tab — every setting has a tooltip. The most important ones:
   - *Environment*: side (buy/sell), inventory, horizon, decision interval, **price levels**
     (in basis points of the price; **negative = passive** — sell above the ask / buy below the bid,
     **positive = aggressive** — towards the other side of the book), fill model, **market impact**, reward,
     and what the agent sees: **price features** (*window*: the lookback relative to the current best ask, so
     price movement is visible; *state*: each snapshot relative to its own best ask) and an optional causal
     **smoothing** filter (moving average or exponential over N states).
   - *Training*: **Model** — *New model* or continue a saved one. Saved models are marked
     ✔ fits the settings / ⚠ trained with different settings / ✖ does not fit; the toolbar always shows
     what the next training does. Then episodes and the DQN hyperparameters.
   - *Evaluation*: number of episodes and the fixed-level baselines
     (default −10, −5, −2, 0, +2, +5 levels: passive and aggressive variants).
3. **▶ Train + Evaluate** (or *Train only* / *Evaluate baselines*). Jobs run in background processes and
   are queued when one is already running.
4. **Jobs** panel (bottom; *View → Jobs panel*, ⌘J): queued, running and finished jobs with progress,
   CPU and memory; *Stop* (after the current episode, saves the model), *Force stop*, reorder the queue,
   "run at most N at once". Jobs left running by a crashed session are detected on start.
5. **Training** tab: execution quality per episode (click a dot to replay it), the reward the agent
   optimizes, exploration ε and loss, and the price levels it chooses.
6. **Evaluation** tab: a plain-language **verdict** — does the agent beat the *best* baseline? — with
   95 % confidence intervals, a table per strategy (quality in $/BTC and bps, share left to the final
   market order, …), the distribution of per-episode differences, and every episode (double-click to replay).
7. **Episode replay**: the recorded book (bid/ask band), every limit order, every fill, the final market
   order, remaining inventory and a step table — optionally all strategies on the same episode.
8. **Runs** tab: every run is saved under `runs/` (settings, every training episode, evaluation, model)
   and can be reopened, its settings reused, or its model evaluated on other data.

### How results are measured

- **Execution quality**: average fill price minus the mid price at the episode start (sells; reversed for
  buys), in $ per BTC and in bps. Higher is better. A market order typically pays half the spread plus
  the price impact of walking the book.
- All strategies run on the **same** randomly drawn test episodes and are compared **pairwise**.
- Episodes are rolling windows that overlap in time, so neighbouring episodes are correlated. Confidence
  intervals account for this (kernel estimator over start times; degrees of freedom = independent time
  windows). The verdict states how many independent windows the result rests on.
- Beating the market order is easy (it pays the spread); the agent has to beat the **best baseline**.

### Simulator assumptions (shown in the app)

- **Realistic fill model** (default): an order fills at book prices only in the state it is placed;
  while resting it fills at its limit price when the other side reaches it.
- **Market impact** (default *episode*): liquidity taken by our own fills stays used up for the rest of the
  episode (a level counts again only with recorded volume beyond what we took). *step* forgets it at every
  decision, *none* turns market impact off.
- **Reward** (default *shortfall*): every fill earns (price − arrival mid) × quantity / inventory, so an
  episode's rewards add up to its execution quality.
- Decisions follow the episode clock (the book as it was at each decision time); limit prices are relative
  to the best price of the order's own side (ask for sells, bid for buys).
- The recorded book cannot react to our orders and there is no queue position (yet), so live results
  will be worse than backtests. Paper trading is planned to measure the difference.

## Market data

Collected or imported data lives in `data/market/` (git-ignored), one Parquet file per venue, pair, kind
and hour, in a format compatible with Tardis.dev's normalized CSV:

```
data/market/<venue>/<PAIR>/book/<YYYY-MM-DD>/<HH>.parquet     L2 book events (new absolute size per level)
data/market/<venue>/<PAIR>/trades/<YYYY-MM-DD>/<HH>.parquet   trades
data/market/<venue>/<PAIR>/cache/…                            resampled replays (built on demand)
```

### Import history from Tardis.dev

Exchanges only provide trade history, not order book history, so historical books come from
[Tardis.dev](https://tardis.dev) (paid; the first day of each month is free). Store the API key in the
macOS Keychain (or set `TARDIS_API_KEY`), never in a file:

```bash
security add-generic-password -U -a tardis -s ctc-executioner -w '<your Tardis API key>'
python -m ctc_app.market.tardis --venue bitfinex --symbol BTC/USD --tardis-symbol BTCUSD \
    --from 2026-11-01 --to 2026-11-10
```

The import streams and is resumable (finished days are skipped). One Bitfinex BTC/USD day is about
11 M book events and 75 MB on disk, imported in a few seconds.

### Collect live data

Start it in the app (**Data → Market data → Live collection → Start collecting**) or from a terminal:

```bash
python -m ctc_app.market.collector --venue bitfinex --symbol BTC/USD --depth 100
```

The collector records the order book (as changes per price level, with a full snapshot every minute and
after reconnects) and trades into `data/market` in the same format as imported history, so collected periods
show up under "Available" in the Data panel. It runs as its own process and keeps going when the app is
closed; the app shows its status and can stop it. Exchanges are accessed through adapters
(`ctc_app/venues`): one generic adapter for every venue `ccxt` supports plus small per-venue profiles, so other
exchanges can be added without touching the rest of the app.

### Paper trading

Paper trading lets a trained agent (and the baselines) trade the live order book of an exchange with simulated
fills; nothing is sent to the exchange.

1. **Setup → Paper**: pick the market and pair (e.g. bitfinex BTC/USD; any venue ccxt supports, starts as
   the pair selected in Data → Market data), the model (or "None" for the baselines only), and **Once, right
   away** or **Repeat every N min**. With a model, side, quantity and timing are the ones it was trained with; without one you
   set them.
2. **▶ Paper trade** in the toolbar. The job appears in the Jobs panel; the **Paper trading** tab shows the
   live book with every strategy's order, the mid price with the agent's order and fills, and the results so
   far, and every order placed (one row per decision: limit price, quantity left, filled, status). **Open
   results** shows them in the Evaluation tab, like a backtest; selecting an episode there lists its orders.

Without the app:

```bash
python -m ctc_app.core.paper_launch --run runs/<run> --venue bitfinex --symbol BTC/USD --once
```

Trade backfill, trade-based fills and sim-vs-live comparison are designed in
[`docs/DESIGN_MARKET_DATA.md`](docs/DESIGN_MARKET_DATA.md) and not implemented yet.

## Tests

```bash
python -m pytest ctc_app/tests
python tools/sanity.py          # can the agent learn in synthetic markets where the answer is known? (~5 min)
```

`tools/sanity.py` trains on three synthetic markets — a steadily rising price (a fixed strategy is best),
an oscillating price (the agent has to read the market to beat every fixed strategy) and the oscillation with
noise (to check filters) — and reports PASS/FAIL. Options: `--market`, `--features`, `--smoothing`,
`--window`, `--episodes`.

Covers inventory accounting, fill and market impact models, buy/sell symmetry, price level semantics,
the episode clock, the reward, the statistics, the job queue, model compatibility checks and the market
data replay (against an independent rebuild of the book).

## Project structure

```
ctc_app/                 desktop app and backtesting engine
  core/                  config, datasets, episodes & baselines, training/evaluation engine,
                         statistics, runs, job queue/worker, model compatibility
  market/                market data storage, Tardis import, streaming replay, array-backed order book
  ui/                    PySide6 + pyqtgraph user interface
  tests/                 pytest suite
ctc_executioner/         order book, match engine, actions (the original framework)
gym_ctc_executioner/     the Gymnasium execution environment
data/events/             the original 2018 order book files
docs/                    thesis report, design notes and HANDOVER.md (current status for developers)
agent_*.py               original scripts (see below)
```

## Original scripts

The scripts from the original project still run (some need the `keras` extra):

```bash
python agent_sb3.py          # Stable-Baselines3 DQN on data/events/ob-train.tsv (artificial book as fallback)
python agent_dqn.py          # Keras DQN (needs the keras extra)
python orderbook_ui.py       # interactive viewer for a .tsv order book (← / → to step through time)
python test_basic.py         # basic environment checks
```

`agent_sb3.py` trains for `nrTrain` steps (100 by default, edit the script), saves the model to
`models/dqn_ctc_executioner_sb3.zip` and tests it for 10 episodes. Using the environment directly:

```python
import gymnasium as gym
import gym_ctc_executioner
from ctc_executioner.orderbook import Orderbook

orderbook = Orderbook()
orderbook.loadFromEvents("data/events/ob-train.tsv")
orderbook.summary()

env = gym.make("ctc-executioner-v0")
env.unwrapped.setOrderbook(orderbook)
obs, info = env.reset()
```

## Troubleshooting

- **The app crashes on start with a Qt error**: make sure the venv is active and `pip install -r
  requirements.txt` ran (PySide6, pyqtgraph).
- **"Model does not fit the settings"**: the chosen model was trained with a different number of price
  levels, lookback, book levels or LSTM size. Choose *New model* in Settings → Training → Model, or load
  the model's run settings (Runs → Use settings).
- **A job seems stuck**: *Stop* waits for the current episode; *Force stop* in the Jobs panel ends it
  immediately.
- **Training is slow**: a smaller LSTM (e.g. 128 units), a longer decision interval and fewer price levels
  speed it up; 1 s decisions make episodes about 10× longer than 10 s.
- **`AttributeError: 'OrderEnforcing' object has no attribute 'setOrderbook'`** (scripts): use
  `env.unwrapped.setOrderbook(orderbook)`.

## Documentation

- Concepts and background: the [academic report](https://github.com/backender/ctc-executioner/blob/master/docs/report.pdf)
  and the [Wiki](https://github.com/backender/ctc-executioner/wiki)
- Current status, decisions and next steps for developers: [`docs/HANDOVER.md`](docs/HANDOVER.md)
- Market data, live collection and trading design: [`docs/DESIGN_MARKET_DATA.md`](docs/DESIGN_MARKET_DATA.md)
