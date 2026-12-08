# Design: live market data, collection and (later) live trading

Status: proposal (2026-12-01), decisions taken (see "Decisions"). Nothing
here is implemented yet.

## Decisions (user, 2026-12-01)

- Library: **ccxt**.
- Venues: **Bitfinex** (preferred), **Kraken** (has account).
- Agent price levels: **basis points** of the price.
- Collector as designed; plus a **batch history collector**.
- Paper trading must **record data at the same time**.

## Goal

1. Connect to exchanges / data providers, pick a venue and trading pair, and
   collect order book and trade data continuously.
2. Train and evaluate on the collected data in the app (replacing the 2018
   files).
3. Later: paper trading on the live feed, then live trading, on any of the
   supported venues, with the same agent.

## What we measured (not assumed)

- Python 3.15 wheels: **ccxt 4.5**, **cryptofeed 3.0**, **tardis-dev 3.1**,
  **pyarrow 26** install; **NautilusTrader only as a pre-release** (2.0.0rc10).
- ccxt: 105 venues via REST, 77 with WebSocket streams. Binance, Bybit, OKX,
  Coinbase, Kraken, Bitfinex, Bitstamp, KuCoin, Gate, Deribit all support
  live order book, live trades, order placement/editing and order/fill
  streams; Binance, Bybit, OKX, Gate, Deribit also have testnets.
- Live probe, 10 s, BTC, top 100 levels (2026-12-01):

  | venue | mid | spread | tick | book updates/s | level changes/s |
  |---|---|---|---|---|---|
  | Binance BTC/USDT | 59,331 | $0.01 | 0.01 | 9 | 185 |
  | Kraken BTC/USD | 59,253 | $0.10 | 0.1 | 78 | 211 |
  | Coinbase BTC/USD | 59,256 | $0.49 | 0.01 | 17 | 218 |

  Bybit spot only accepts depth 1/50/200/1000 (venue quirks exist).
- Consequences:
  - ~200 level changes/s ≈ 17 M events/day per venue and pair → compressed
    columnar storage, hourly files; the book has to be resampled (e.g. to
    1 s) to train at today's speed.
  - The env's fixed $0.10 price levels (±$5 = ±0.8 bps at $59k) and the
    2018 spread ($11.69 vs $0.01–0.49 today) do not transfer. **Price
    levels must be instrument-aware** (ticks or bps) before training on new
    data. This is the "more general agent interface" item postponed on
    2026-12-01; it becomes a prerequisite.

## Venue facts (measured 2026-12-01)

| | Bitfinex BTC/USD | Kraken BTC/USD |
|---|---|---|
| WS book depth via ccxt | 25 or 100 levels | up to 1000 |
| updates/s | ~12–15 | ~96 |
| price grid | 5 significant digits (≈ $1 at $59k, 0.17 bps) | $0.10 |
| order-by-order book (L3) | yes, raw book (`params={"prec": "R0"}`), each entry carries the order id | not checked (needs authentication on Kraken) |
| trade history over REST | yes (2019 and earlier) | yes (2019 and earlier) |
| order book history over REST | no (current snapshot only) | no |
| Tardis history | since 2019-05-23: book, raw_book, trades | since 2019-06-04: book, trade |
| spot testnet | **no** | **no** |

No spot testnet on either venue: the "testnet" milestone becomes **tiny
live orders** with strict limits after paper trading.

## Library choice

| option | data | trading | venues | fit |
|---|---|---|---|---|
| **ccxt (recommended)** | WebSocket books + trades (book state per update, we derive deltas) | unified create/edit/cancel, order + fill streams, sandbox/testnet switch | 77 WS / 105 REST | one library for collection, paper and live; pure Python; widely used |
| cryptofeed | native L2 deltas, checksums, ~40 venues | no order placement | ~40 | very good collector, but needs a second library for trading |
| NautilusTrader | adapters + Rust order book | full OMS, backtest = live code | ~15 | powerful but would replace our engine/UI; only a pre-release on 3.15 |
| Tardis.dev (provider) | historical tick-level L2 + trades, many venues | – | ~40 | paid (first day of each month free); best way to get months of history now |

Recommendation: **ccxt** behind our own interfaces (below), so venues come for
free and a second implementation (cryptofeed for data, Nautilus or a venue SDK
for execution) can be added later without touching the agent. Optionally a
**Tardis importer** to backfill history without waiting weeks.

## Architecture

```
                 ┌────────────── ctc_app.venues ──────────────┐
 exchange WS ──► │ MarketDataSource (ccxt impl, later others) │──► normalized events
                 │ Broker           (paper / ccxt testnet /   │◄── orders from agent
                 │                   ccxt live)               │──► fills, order states
                 └────────────────────────────────────────────┘
                        │ events
                        ▼
 Collector process ──► Recorder ──► data/market/<venue>/<symbol>/<date>/<hour>.parquet
 (one per venue,                      + manifest.json (instrument, depth, gaps, versions)
  survives the UI)    status.json ──► app shows health (rate, last event, gaps, size)
                        │
                        ▼
 Dataset loader ──► Orderbook (resampled, e.g. 1 s) ──► ExecutionEnv ──► train / evaluate
                                                         (instrument-aware levels)
 Live session  ──► same events ──► live Orderbook ──► agent ──► Broker
```

### Interfaces (ctc_app/venues)

```python
class MarketDataSource:      # async
    async def instruments(self) -> list[Instrument]          # symbol, tick size, lot size, min notional
    async def stream(self, symbol, depth) -> AsyncIterator[Event]   # BookSnapshot | BookDelta | Trade | Gap
    async def close(self)

class Broker:                # async
    async def place_limit(self, symbol, side, qty, price, client_id) -> Order
    async def amend(self, order_id, price=None, qty=None) -> Order
    async def cancel(self, order_id)
    async def orders(self) -> AsyncIterator[OrderUpdate]      # acks, partial fills, fills, cancels
    async def balances(self) -> dict
```

Event fields: `venue, symbol, ts_exchange, ts_local (ns), seq` and for
deltas `side, price, size` (new absolute size, 0 = removed — the semantics
the order book code already uses), for trades `id, price, qty, aggressor`.

ccxt returns the book state, not deltas: the source diffs consecutive
top-N states into deltas and emits a full snapshot at start, after every
reconnect, and every 60 s. Levels that leave the top-N window are reported
as removed; the manifest records N so the loader only trusts the top
levels.

### History (batch collector)

Exchanges only serve **trade** history; **order book history does not
exist at the exchanges** (REST returns the current snapshot only). So:

| data | source |
|---|---|
| trades, any period | exchange REST (free, rate limited), e.g. Bitfinex/Kraken back to 2019 |
| order books (L2), past | Tardis.dev (paid API key; the first day of every month is free) |
| order-by-order (L3), past | Tardis.dev `raw_book` (Bitfinex) |
| everything, from now on | our live collector |

A batch job ("backfill") downloads a time range from these sources and
writes it in **the same format as the live collector**, so the loader does
not care where data came from. The manifest records the source per hour;
overlapping hours are de-duplicated (prefer live, then Tardis).

### Storage format: Tardis-compatible

Verified on the free Tardis sample (Bitfinex BTCUSD, 2026-11-01):

```
incremental_book_L2: exchange,symbol,timestamp,local_timestamp,is_snapshot,side,price,amount
trades:              exchange,symbol,timestamp,local_timestamp,id,side,price,amount
```

Timestamps in µs (exchange and local receive time); `amount` in the book is
the new absolute size of the level (0 = removed), exactly the semantics the
order book code uses since the 2026-11-29 rewrite. **We adopt this schema
as our on-disk schema**, so Tardis imports need no translation and the live
collector writes the same columns (plus `seq` where the venue has one).

### Storage

- Parquet (pyarrow), one file per venue / symbol / data type / hour,
  written via a temp file + rename (a crash loses at most the open buffer,
  flushed every ~5 s).
- `manifest.json` per symbol: instrument metadata, depth, time coverage,
  gaps (disconnects, sequence breaks), library versions.
- Old 2018 `.tsv` files stay supported through the current loader.

### Collector (also the hub for paper trading)

- `python -m ctc_app.collect --venue bitfinex --symbol BTC/USD --depth 100`,
  a long-running process independent of the UI (collection runs for days;
  closing the app must not stop it). Reconnects with backoff, resyncs from
  a snapshot, records gaps.
- Writes `status.json` every few seconds (events/s, last event age, gaps,
  reconnects, file sizes, free disk). The app's Jobs panel lists collectors
  (same pid-file mechanism as training jobs) with start/stop.
- Clock: local timestamps plus exchange timestamps; the 2018 data had a
  3600 s trade offset from a timestamp bug, so both are kept.
- **One connection, many consumers:** the collector also publishes its
  events on a local socket. Paper trading sessions (and later live
  sessions) subscribe to it instead of opening their own connection, so
  recording continues uninterrupted while sessions start and stop, and a
  session's market data is exactly what was recorded. Starting a paper
  session starts a collector for that pair if none is running. The session
  records its own decisions, orders and fills in its run folder.
- On Bitfinex the collector records the L2 book, trades and (optionally) the
  raw L3 book.

### Order book engine: what has to change

Input is already "LOB events" at L2: the 2018 files, Tardis
`incremental_book_L2` and our collector all use "set level price to size".
What does **not** scale is the in-memory model:

| | today | needed |
|---|---|---|
| states | full copy of the book per timestamp, as Python objects (2.9 M objects for 4,933 states of the 2018 data) | event log + **numpy arrays of the top N levels** at a resampled interval |
| one day of Bitfinex at 1 s, top 100 | ≈ 17 M objects, several GB | 86,400 × 2 × 100 × 2 floats ≈ 280 MB (top 20: 55 MB) |
| replay | whole file in pandas, Python loop | chunked per hour, cached per (dataset, interval, depth) |
| gaps / resyncs | none (one file = one session) | snapshot markers reset the book; gaps excluded from episodes |
| matching | `OrderbookState` objects | same interface backed by array views |

So: keep L2 events as input, rebuild `Orderbook` on arrays with resampling
and gap handling (milestone M2a). The existing tests (replay vs reference,
mirror test, fill model) carry over and guard the rewrite.

**L3 (order-by-order)** is a separate, optional step: it gives each order's
exact queue position, which would remove the main remaining simulator
weakness ("no queue position"). With L2 only, a standard approximation is
used (join the back of the queue; queue ahead shrinks with trades at that
price and proportionally with cancels). Plan: record L3 on Bitfinex from
the start (cheap), use L2 + trades for training first, add an L3 fill model
later.

### Training on collected data

- Data panel becomes a dataset browser: venue → symbol → coverage timeline;
  train and test are chosen as **time ranges** (test after train), gaps are
  excluded from episode starts.
- Loader resamples the event stream to book states at a chosen interval
  (default 1 s, configurable down to e.g. 100 ms) and keeps trades.
- Env gets the instrument (tick size, lot size) and **price levels in ticks
  or bps** instead of $0.10.

### Paper trading (design, 2026-12-04; first version built 2026-12-08, see HANDOVER)

Built so far: live book + sessions with the backtest fill rule, in-app tab and CLI; the app
connects to the exchange itself. Still open: collector live stream, trade-based fills, sim-vs-live comparison.

Status of the prerequisites: venue adapters (`ctc_app/venues`) and the live
collector (`ctc_app/market/collector.py`) are implemented; the `Broker`
interface is defined in `venues/base.py` but not implemented.

```
Bitfinex ──WebSocket──► Collector (adapter) ──► Parquet files       (recording)
                            │
                            └── local live stream (this machine)
                                      │
                         ┌────────────┴─────────────┐
                         ▼                          ▼
                 Paper session A              Paper session B …
          live book → features → model → order → PaperBroker (simulated fills)
                         │
                         ▼
                 run folder: episodes, orders, fills (same format as backtests)
```

1. **Live stream from the collector.** The collector also publishes its book
   states and trades on a local socket (e.g. a Unix socket or localhost TCP;
   address in collector.json). Paper sessions subscribe; one exchange
   connection serves everything, and sessions can start/stop without
   interrupting the recording. A session starts a collector if none runs.
2. **Paper session = the backtest loop in real time.** A live book keeps a
   rolling window of resampled states (same sampling as replay.py), features
   via `features.book_features`, the run's model (locked settings) decides
   every decision interval, episodes start on a schedule (e.g. every 5 min).
   **Shadow baselines**: paper orders do not affect the market, so the agent
   and all fixed strategies trade the same live episodes → paired comparison
   and the existing Evaluation view (verdict, CIs, replay) apply unchanged.
3. **PaperBroker** (implements `Broker`): marketable orders fill against the
   live book (as in the simulator); a resting passive order fills only when
   real trades print at or through its price, after the volume queued ahead of
   it at that price has traded (stricter than the book-only rule; possible
   because trades are recorded). Record both fill rules to quantify the
   difference.
4. **Sim-vs-live check.** Paper episodes are recorded data, so the same
   episodes can be re-run in the backtest simulator; comparing both shows how
   optimistic the simulator is — required before trusting backtests or risking
   money.
5. **Real trading later:** replace the PaperBroker by a ccxt broker (tiny
   sizes first), hard limits, kill switch; the decision loop stays the same.

UI: a "Paper trading" tab (model from a run, venue/pair, side, inventory,
horizon, episode schedule, Start/Stop, live view of the current episode reusing
the replay/Agent's view, growing results table); the session also appears in
the Jobs panel and as a run in the Runs tab.

Implementation order: (1) collector live stream + live book (verify it yields
the same states as replaying the recorded data), (2) PaperBroker + headless
paper session (CLI) writing runs, (3) paper-vs-backtest comparison on identical
data, (4) the Paper trading tab.

Open decisions for the user: episode schedule (every N minutes vs back to
back); paper fill rule (trade-based recommended, record both); shadow
baselines (recommended).

### Path to live trading

1. **Paper trading**: the agent runs on the live stream in real time; a
   `PaperBroker` fills orders with the realistic fill model, and passive
   orders fill only when real trades print through their price (stricter
   than book-only matching).
2. **Tiny live orders** (Bitfinex and Kraken have no spot testnet):
   `CcxtBroker` with minimal sizes and strict limits, to validate the order
   path with real money at negligible risk.
3. **Live**: same broker against the real venue with hard risk limits (max
   order size, max position, max daily loss, max orders per minute), a kill
   switch in the UI, and API keys in the macOS Keychain (trade-only keys,
   no withdrawal permission; never in config files or the repo).

## Milestones

- **M2a** venue layer (ccxt), live collector (Bitfinex, Kraken) writing the
  Tardis-compatible Parquet format; array-based `Orderbook` with
  resampling and gaps; price levels in bps; train/evaluate on collected
  data with time-range split.
- **M2b** batch history: exchange trade backfill + Tardis importer (test
  with the free first-of-month days); collection and backfill in the UI
  (start/stop, health, coverage timeline).
- **M3** paper trading as a subscriber of the collector (recording
  continues), with a trade-based fill model.
- **M4** tiny live orders on Bitfinex. **M5** live trading with risk limits.

## Open questions

1. Tardis: buy a plan for history (Bitfinex BTC/USD book + trades), or
   start with the free first-of-month days and our own collection?
2. Which pairs besides BTC/USD?
3. Where data lives (it grows by hundreds of MB per pair and day): inside
   the project (`data/market`, git-ignored) or a separate folder/disk?
