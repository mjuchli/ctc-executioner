# Order placement with Reinforcement Learning 

CTC-Executioner is a tool that provides an on-demand execution/placement strategy for limit orders on crypto currency markets using Reinforcement Learning techniques. The underlying framework provides functionalities which allow to analyse order book data and derive features thereof. Those findings can then be used in order to dynamically update the decision making process of the execution strategy.

The methods being used are based on a research project (master thesis) currently proceeding at TU Delft.

![Training an execution agent in the desktop app: the pipeline on the left, the agent's learning curves on the right](docs/images/app-training.png)

*The desktop app training an agent on a synthetic oscillating market, where the best action depends on the phase
of the price cycle and a working agent beats every fixed strategy (verdict below). The app is built to make it
obvious whether an agent really beats simple strategies, on synthetic and on real order book data alike.*

**Try it in a few minutes** (details under [Installation](#installation) and [Desktop app](#desktop-app)):

1. Set up the environment as described under [Installation](#installation), then start the app: `python -m ctc_app`.
2. In **Run**, open **3 Training**, set the data to *Synthetic market* with the *Oscillating* preset and the episodes
   to 10,000. Everything else can stay as it is: a new QR-DQN model, selling 1 BTC within 100 s.
3. Press **▶ Start Train + Evaluate**. On a recent Apple-silicon Mac this takes a couple of minutes; the charts fill in
   while it trains, and the **Evaluation** tab then tells you plainly whether the agent beat the best fixed strategy.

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

The window has three pages: **Run**, **History** and **Data**, and a **Jobs and log** panel at the bottom
(*View → Jobs and log panel*, ⌘J).

**Run** — the pipeline on the left, the results of the job you are looking at on the right. The pipeline has
four cards; click one to open it (one is open at a time, the others show a one-line summary):

1. **Strategy**: *Execution* (placing a quantity as well as possible within a time limit). Market making is
   planned.
2. **Model**: *Select existing* (a saved model of the current simulator; its settings are loaded, and those that
   define it are locked), *Configure new*, or *Baselines only* (no model; the fixed-level baselines trade).
   The model holds the **trade** (side, inventory, horizon, decision interval), the agent (algorithm, LSTM,
   quantiles) and, under collapsed headings, the price levels (in basis points of the price; **negative =
   passive** — sell above the ask / buy below the bid, **positive = aggressive**), what the agent sees (*window*:
   the lookback relative to the current best ask, so price movement is visible; *state*: each snapshot relative
   to its own best ask; optional causal smoothing) and the simulator assumptions (fill model, **market impact**,
   reward).
3. **Training** (optional): the data to train on — *Market data* (venue, pair, training period; *Suggest split*
   uses the first 70 % of the available hours for training and the last 30 % for testing) or a *Synthetic market*
   with a known answer — and the episodes and hyperparameters. The book is replayed and sampled (default every
   1000 ms, 50 levels); the first use of a period builds a cache (~7 s per day of data), later runs load
   instantly. With an existing model, training continues it.
4. **Evaluation** (optional): *Market data* (a test period, number of episodes) or **Paper trading** (the live
   book of an exchange, once or repeatedly, see [Paper trading](#paper-trading)), and the fixed-level baselines
   (default −10, −5, −2, 0, +2, +5 levels: passive and aggressive variants). While training is off, the data
   picker moves into this card.

The button below the cards says what will happen, following what is switched on: *Train + Evaluate*,
*Train*, *Evaluate*, *Evaluate baselines*, *Paper trade* or *Train + Paper trade* (the paper trading is queued
when the training has finished). A new model is always trained, baselines never are. Jobs run in background
processes and are queued when one is already running; *Stop* ends the job shown after its current episode and
saves the model. The right side shows the job selected in the Jobs panel:

- **Training**: execution quality per episode (click a dot to replay it), the reward the agent optimizes,
  exploration ε and loss, and the price levels it chooses.
- **Evaluation**: a plain-language **verdict** — does the agent beat the *best* baseline? — with 95 % confidence
  intervals, a table per strategy (quality in $/BTC and bps, share left to the final market order, …), the
  distribution of per-episode differences, and every episode (select one to see its orders, double-click to
  replay).
- **Episode replay**: the recorded book (bid/ask band), every limit order, every fill, the final market order,
  remaining inventory and a step table — optionally all strategies on the same episode.
- **Paper trading** (paper jobs): the live book and the strategies' orders, see below.

![The Evaluation verdict: the agent beat the best baseline by +3.69 ± 1.57 $/BTC, with a table of every strategy](docs/images/app-verdict.png)

*The verdict for the run above. On real market data the same view tells you just as plainly when the agent does
not beat the baselines.*

**History** — every run is saved under `runs/` (settings, every training episode, evaluation, model). Open it on
the Run page, copy its settings into the pipeline, or set the pipeline up to evaluate or paper trade its model
(you then press Start).

**Data** — the library of stored market data (venues, pairs, available periods, size), live collection and how
to import history (see [Market data](#market-data)). Which data a run uses is chosen in the Training and
Evaluation cards.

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

Start it in the app (**Data** page → *Live collection* → *Start collecting*) or from a terminal:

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

1. In the pipeline, choose the model (an existing one, or *Baselines only*) and set **Evaluation → Paper trading**:
   the market and pair (any venue ccxt supports; they start as the pair selected for the data), and **Once, right
   away** or **Repeat every N min**. With a model, side, quantity and timing are the ones it was trained with;
   with *Baselines only* they are the trade set in the Model card. With *Training* on too, the new model is
   trained first and then paper trades.
2. **▶ Paper trade** (the button below the cards). The job appears in the Jobs panel; the **Paper trading** tab
   shows the live book with every strategy's order, the mid price with the agent's order and fills, and the
   results so far, and every order placed (one row per decision: limit price, quantity left, filled, status).
   **Open results** shows them in the Evaluation tab, like a backtest; selecting an episode there lists its
   orders. On the **History** page, *Paper trade model* sets this up for a saved model.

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
  levels, lookback, book levels or LSTM size. Choose *Configure new* in the Model card, or select the model again to
  load its run's settings.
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
