"""Run configuration.

Every setting the UI exposes lives here, with a help text that the UI shows
as a tooltip. A config is saved with every run so results can be traced back
to exactly the settings that produced them.
"""

import json
from dataclasses import asdict, dataclass, field, fields


# Version of the simulator (environment, matching, features). Bump it whenever
# a change alters what a model sees or what its actions do: saved models of
# another version cannot be continued or evaluated.
#   1: everything before 2026-12-02 (runs without a sim_version)
#   2: price features in bps from the best ask
#   3: feature representation ("window" by default) and smoothing filters
#   4: shortfall reward in bps of the arrival price (was $)
SIM_VERSION = 4


def setting(default, help, **meta):
    """A config field with UI metadata (help text, min/max, step, choices)."""
    if isinstance(default, list):
        return field(default_factory=lambda: list(default), metadata={"help": help, **meta})
    return field(default=default, metadata={"help": help, **meta})


@dataclass
class DataConfig:
    source: str = setting(
        "files", "files: order book event files (.tsv). market: collected or imported market data. synthetic: a "
                 "generated market with a known answer, to test whether the agent learns.",
        choices=["files", "market", "synthetic"])
    folder: str = setting("data/events", "Folder with order book event files (.tsv).")
    train_files: list = setting([], "Files the agent trains on.")
    test_files: list = setting(
        [], "Files used for evaluation. Keep them separate from the training files to measure out-of-sample performance."
    )
    venue: str = setting("bitfinex", "Venue of the market data.")
    symbol: str = setting("BTC/USD", "Trading pair of the market data.")
    train_start: str = setting("", "Start of the training period (UTC, YYYY-MM-DD HH:MM).")
    train_end: str = setting("", "End of the training period (UTC, exclusive).")
    test_start: str = setting("", "Start of the test period (UTC). Should be after the training period.")
    test_end: str = setting("", "End of the test period (UTC, exclusive).")
    interval_ms: int = setting(1000, "Book samples per interval: the book is replayed and sampled every this many ms.",
                               min=50, max=60_000, step=50)
    depth: int = setting(50, "Book levels per side kept per sample (the match engine fills against them).",
                         min=5, max=500)
    syn_trend: float = setting(5.0, "Synthetic: price trend in bps per 100 s (negative = falling).",
                               min=-100.0, max=100.0, step=1.0, decimals=2)
    syn_amplitude: float = setting(0.0, "Synthetic: amplitude of the price wave in bps.", min=0.0, max=500.0, step=1.0,
                                   decimals=2)
    syn_period: float = setting(400.0, "Synthetic: period of the price wave in seconds.", min=2.0, max=100_000.0,
                                step=50.0, decimals=0)
    syn_noise: float = setting(0.0, "Synthetic: random noise per second in bps (standard deviation).", min=0.0,
                               max=100.0, step=0.5, decimals=2)
    syn_train_hours: float = setting(3.0, "Synthetic: hours of training data.", min=0.25, max=200.0, step=0.5,
                                     decimals=2)
    syn_test_hours: float = setting(1.0, "Synthetic: hours of test data, following the training data.", min=0.25,
                                    max=200.0, step=0.5, decimals=2)
    syn_seed: int = setting(7, "Synthetic: seed of the random noise.", min=0, max=2**31 - 1)

    def train_keys(self):
        """Dataset keys to train on (file paths, market or synthetic data keys)."""
        if self.source == "market":
            return [self._market_key(self.train_start, self.train_end)]
        if self.source == "synthetic":
            return [self._synthetic_key(0, self.syn_train_hours)]
        return list(self.train_files)

    def test_keys(self):
        if self.source == "market":
            return [self._market_key(self.test_start, self.test_end)]
        if self.source == "synthetic":
            from ctc_app.market.synthetic import GAP_S

            return [self._synthetic_key(int(self.syn_train_hours * 3600) + GAP_S, self.syn_test_hours)]
        return list(self.test_files)

    def _synthetic_key(self, start_s, hours):
        from ctc_app.core.datasets import synthetic_key

        return synthetic_key(self.syn_trend, self.syn_amplitude, self.syn_period, self.syn_noise, self.syn_seed,
                             start_s, hours)

    def _market_key(self, start, end):
        from ctc_app.core.datasets import market_key

        return market_key(self.venue, self.symbol, start.strip(), end.strip(), self.interval_ms, self.depth)


@dataclass
class EnvConfig:
    side: str = setting("SELL", "Whether the agent has to sell or buy the inventory.", choices=["SELL", "BUY"])
    inventory: float = setting(1.0, "Quantity (BTC) to execute per episode.", min=0.01, max=100.0, step=0.1)
    horizon: int = setting(
        100, "Seconds the agent has to execute the inventory. What is left at the end is sold/bought with a market order.",
        min=10, max=3600, step=10,
    )
    step_seconds: int = setting(
        10, "Seconds between decisions. The agent can re-place its limit order this often.", min=1, max=600, step=1
    )
    level_unit: str = setting(
        "bps",
        "Size of one price level. bps: 0.01 % of the price (means the same at any price level). usd: $0.10 "
        "(the original setting, made for BTC at ~$10k in 2018).",
        choices=["bps", "usd"],
    )
    level_min: int = setting(
        -10,
        "Most passive price level. Levels are relative to the best price on your own side (ask for sells, bid "
        "for buys). Negative = passive, a better price for you: a sell at −10 is placed 10 levels above the ask, a "
        "buy at −10 10 levels below the bid. Positive = aggressive: a sell at +10 is 10 levels below the ask, a "
        "buy 10 levels above the bid.",
        min=-500, max=0,
    )
    level_max: int = setting(
        10,
        "Most aggressive price level (positive = towards the other side of the book: sells lower, buys higher). "
        "To cross the spread with a limit order, it must exceed the spread in levels.",
        min=0, max=500,
    )
    level_step: int = setting(1, "Spacing of the selectable price levels.", min=1, max=50)
    lookback: int = setting(
        25, "Number of past order book states in the observation.", min=1, max=200
    )
    book_size: int = setting(10, "Order book levels per side in the observation.", min=1, max=100)
    features: str = setting(
        "window",
        "How the agent sees book prices. window: every state in the lookback relative to the current best ask, in "
        "bps, so it sees where the price came from. state: every state relative to its own best ask (shape of each "
        "snapshot only, no price movement; the agent then cannot react to trends).",
        choices=["window", "state"],
    )
    smoothing: str = setting(
        "none",
        "Filter applied to the features over time, using only the current and earlier states (no look-ahead). "
        "moving average: mean of the last N states. exponential: exponentially weighted with span N. Reduces "
        "noise, at the cost of reacting later.",
        choices=["none", "moving average", "exponential"],
    )
    smoothing_window: int = setting(5, "N, the number of states the smoothing filter spans.", min=1, max=500)
    fill_model: str = setting(
        "realistic",
        "How the simulator fills limit orders. realistic: an order fills at book prices only when placed; "
        "while resting it fills at its limit price, and liquidity it used is not reused within the same step. "
        "original: every order book state fills the order as if it had just arrived, at book prices and "
        "reusing the same liquidity. original overstates how well passive orders do.",
        choices=["realistic", "original"],
    )
    market_impact: str = setting(
        "episode",
        "How long liquidity taken by our own fills stays used up (realistic fill model only). The recorded book "
        "never shows our trades, so without this the same volume can fill us again. episode: for the rest of the "
        "episode; a price level counts again only with volume beyond what we took (conservative). step: only "
        "within one decision step. none: our fills never deplete the book (no market impact).",
        choices=["episode", "step", "none"],
    )
    reward: str = setting(
        "shortfall",
        "What the agent is rewarded for. shortfall: every fill earns its price improvement over the mid at the "
        "episode start, in bps, weighted by quantity / inventory (mirrored for buys), so the rewards of an episode "
        "add up to its execution quality in bps. "
        "original: legacy reward that pays the average price of all fills again at the end, counting early "
        "fills twice; it teaches the agent to avoid early fills.",
        choices=["shortfall", "original"],
    )


    def history(self):
        """Past states an observation reads: lookback plus filter warm-up."""
        from ctc_executioner.features import history

        return history(self.lookback, self.smoothing, self.smoothing_window)


@dataclass
class TrainConfig:
    algorithm: str = setting(
        "QR-DQN",
        "Learning algorithm. DQN: the original agent. Double DQN: DQN with a target that does not overestimate "
        "actions whose few outcomes were lucky (helps when rare passive fills look better than they are). "
        "QR-DQN: learns the distribution of outcomes, not only their mean; often more robust with noisy rewards.",
        choices=["DQN", "Double DQN", "QR-DQN"],
    )
    init_model: str = setting(
        "", "Train a new model from scratch, or continue training a saved one. A saved model only fits the settings "
            "it was trained with, so selecting one loads its settings and locks those that define it (price levels, "
            "lookback, book levels, side, LSTM size). ✔ usable, ⚠ some unlocked settings differ from training, "
            "✖ not usable (trained with an older simulator)."
    )
    episodes: int = setting(3000, "Number of training episodes.", min=1, max=1_000_000, step=100)
    learning_rate: float = setting(1e-3, "Adam learning rate of the Q-network.", min=1e-6, max=1.0, step=1e-4, decimals=6)
    buffer_size: int = setting(50_000, "Replay buffer size (transitions).", min=100, max=10_000_000, step=1000)
    learning_starts: int = setting(
        1000, "Transitions collected with the initial exploration before learning starts.", min=0, max=1_000_000
    )
    batch_size: int = setting(
        128, "Transitions per gradient step. With an update every 4 steps, 128 learns from as many transitions per "
             "step as 32 every step, but runs much faster (especially on the Apple GPU).", min=1, max=4096)
    gamma: float = setting(0.99, "Discount factor for future rewards.", min=0.0, max=1.0, step=0.01, decimals=3)
    tau: float = setting(
        1.0, "Soft update rate of the target network (1.0 = hard copy).", min=0.0, max=1.0, step=0.01, decimals=3
    )
    target_update_interval: int = setting(500, "Steps between target network updates.", min=1, max=1_000_000)
    train_freq: int = setting(4, "Environment steps between gradient updates.", min=1, max=1000)
    gradient_steps: int = setting(1, "Gradient steps per update.", min=1, max=100)
    exploration_fraction: float = setting(
        0.3, "Fraction of the training (by steps) over which epsilon decays from initial to final.",
        min=0.0, max=1.0, step=0.05, decimals=3,
    )
    exploration_initial: float = setting(1.0, "Epsilon at the start: probability of a random action.", min=0.0, max=1.0, step=0.05, decimals=3)
    exploration_final: float = setting(0.05, "Epsilon after the decay.", min=0.0, max=1.0, step=0.01, decimals=3)
    lstm_units: int = setting(128, "Hidden units of the LSTM that reads the order book history.", min=8, max=4096)
    n_quantiles: int = setting(
        50, "QR-DQN only: number of quantiles of the outcome distribution the network learns per action.",
        min=2, max=500)
    seed: int = setting(0, "Random seed for training (episode sampling, network init, exploration).", min=0, max=2**31 - 1)
    device: str = setting(
        "mps", "Where the network is trained: mps (the Apple GPU; falls back to cpu if not available) or cpu. "
               "On an M5 Max with batch 128 and an update every 4 steps: ~390 steps/s vs ~120 on one CPU core.",
        choices=["cpu", "mps"],
    )
    cpu_threads: int = setting(
        1, "CPU threads for the network. Small networks are often fastest with few threads; several jobs at once "
           "should share the cores.", min=1, max=64,
    )


# Training defaults per algorithm, applied when an algorithm is chosen for a
# new model (Settings → Training → Learning algorithm); values not listed keep
# the TrainConfig defaults. From tuning study 2 (2026-12-03, simulator v4 / bps
# reward, synthetic Oscillating market, 6,000 episodes, seeds 0 and 1; agent
# minus best fixed strategy in bps), learning rate {1e-3, 5e-4, 1e-4} ×
# target update {250, 500}:
#   DQN        1e-3 / 250: +3.16, +2.44 (but expects ~+7 while getting 0..+3)
#   Double DQN 1e-3 / 500: +2.59, +2.43 (better calibrated)
#   QR-DQN     1e-3 / 500: +2.94, +3.33 (best and most consistent)
# Learning rate 1e-4 never learned within 6,000 episodes. MPS training is not
# bit-reproducible: single runs vary, so only patterns over seeds count.
ALGORITHM_DEFAULTS = {
    "DQN": {"learning_rate": 1e-3, "target_update_interval": 250},
    "Double DQN": {"learning_rate": 1e-3, "target_update_interval": 500},
    "QR-DQN": {"learning_rate": 1e-3, "target_update_interval": 500, "n_quantiles": 50},
}


@dataclass
class EvalConfig:
    episodes: int = setting(
        200, "Number of evaluation episodes. Every strategy runs on the same episodes.", min=1, max=100_000, step=50
    )
    seed: int = setting(1, "Random seed for picking the evaluation episodes.", min=0, max=2**31 - 1)
    limit_levels: list = setting(
        [-10, -5, -2, 0, 2, 5],
        "Baselines that re-place a limit order at a fixed level every step and send the rest as a market order at "
        "the end. 0 = at the best price of your side (ask for sells, bid for buys). Negative = passive: a better "
        "price for you (sell above the ask, buy below the bid), may not fill. Positive = aggressive: crosses "
        "towards the other side to fill sooner.",
    )
    include_random: bool = setting(True, "Include a baseline that picks random levels.")


@dataclass
class PaperConfig:
    venue: str = setting("", "Exchange to paper trade on (any venue ccxt supports, e.g. bitfinex).")
    symbol: str = setting("", "Pair to paper trade, e.g. BTC/USD.")
    model: str = setting(
        "", "Model that trades (model.zip of a run), or empty for the baselines only. With a model, the side, "
            "quantity, horizon and decision interval are the ones it was trained with."
    )
    mode: str = setting(
        "once", "once: one execution right away, then the job ends. repeat: a new execution every interval until "
                "stopped.", choices=["once", "repeat"],
    )
    every_min: float = setting(5.0, "repeat: minutes between execution starts (at least the horizon).",
                               min=0.5, max=1440.0, step=0.5, decimals=1)
    baselines: bool = setting(
        True, "Let the baselines (Evaluation settings) trade the same executions, so the agent can be compared "
              "with them. Paper orders do not move the market, so this costs nothing."
    )
    # Without a model (baselines only) the trade is free to choose:
    side: str = setting("SELL", "Sell or buy.", choices=["SELL", "BUY"])
    inventory: float = setting(1.0, "Quantity to execute.", min=0.0001, max=1000.0, step=0.1, decimals=4)
    horizon: int = setting(100, "Seconds to execute it; the rest is a market order at the end.", min=10, max=3600, step=10)
    step_seconds: int = setting(10, "Seconds between decisions (re-placing the limit order).", min=1, max=600)


@dataclass
class RunConfig:
    name: str = setting("run", "Name of the run, used in the run folder name.")
    strategy: str = setting(
        "execution", "What the agent does. execution: trade a given quantity as well as possible within a time "
                     "limit. market making: quote both sides of the book (planned, not implemented yet).",
        choices=["execution", "market making"],
    )
    data: DataConfig = field(default_factory=DataConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    paper: PaperConfig = field(default_factory=PaperConfig)
    sim_version: int = SIM_VERSION

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        def build(cls, values):
            known = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in (values or {}).items() if k in known})

        return RunConfig(
            name=d.get("name", "run"),
            strategy=d.get("strategy", "execution"),
            data=build(DataConfig, d.get("data")),
            env=build(EnvConfig, d.get("env")),
            train=build(TrainConfig, d.get("train")),
            eval=build(EvalConfig, d.get("eval")),
            paper=build(PaperConfig, d.get("paper")),
            sim_version=d.get("sim_version", 1),
        )

    # Earlier default baseline lists; settings that still have one were never
    # customised and get the current default (with passive baselines).
    OLD_DEFAULT_LIMIT_LEVELS = ([0, 5, 10], [0, 2, 5])

    def upgrade_defaults(self):
        """Replaces untouched old defaults in restored app settings (not in
        saved runs, which must keep what was actually used). Returns the
        names of the upgraded settings."""
        upgraded = []
        t, new = self.train, TrainConfig()
        # Old speed-related defaults (CPU-era): batch 32 every step, LSTM 512,
        # soft target updates every 100 steps, exploration over 10 %.
        old_speed = {"batch_size": 32, "train_freq": 1, "lstm_units": 512, "tau": 0.01,
                     "target_update_interval": 100, "exploration_fraction": 0.1, "learning_starts": 100,
                     "device": "cpu", "cpu_threads": 4}
        changed = [k for k, old in old_speed.items() if getattr(t, k) == old]
        for k in changed:
            setattr(t, k, getattr(new, k))
        if changed:
            upgraded.append("Training (faster defaults): " + ", ".join("%s → %s" % (k, getattr(t, k)) for k in changed))
        if self.eval.limit_levels in self.OLD_DEFAULT_LIMIT_LEVELS:
            self.eval.limit_levels = EvalConfig().limit_levels
            upgraded.append("Fixed-level baselines → %s" % ", ".join("%+d" % l if l else "0" for l in self.eval.limit_levels))
        return upgraded

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @staticmethod
    def load(path):
        with open(path) as f:
            return RunConfig.from_dict(json.load(f))

    def validate(self):
        """Returns a list of problems that would make a run fail or mislead."""
        problems = []
        e = self.env
        if e.horizon % e.step_seconds != 0:
            problems.append("Horizon must be a multiple of the decision interval.")
        if e.level_min > e.level_max:
            problems.append("Lowest level must not be above the highest level.")
        if e.inventory <= 0:
            problems.append("Inventory must be positive.")
        d = self.data
        if d.source == "synthetic":
            pass  # every combination of the (bounded) parameters is valid
        elif d.source == "market":
            from ctc_app.core.datasets import utc_us

            for label, start, end in (("training", d.train_start, d.train_end), ("test", d.test_start, d.test_end)):
                try:
                    if utc_us(end) <= utc_us(start):
                        problems.append("The %s period must end after it starts." % label)
                except ValueError:
                    problems.append("Enter the %s period as YYYY-MM-DD HH:MM (UTC)." % label)
        else:
            if not d.train_files:
                problems.append("Select at least one training file.")
            if not d.test_files:
                problems.append("Select at least one test file.")
        t = self.train
        if t.exploration_final > t.exploration_initial:
            problems.append("Final epsilon is above initial epsilon.")
        return problems

    def warnings(self):
        """Returns settings that work but make results less trustworthy."""
        warnings = []
        d = self.data
        if d.source == "market":
            from ctc_app.core.datasets import utc_us

            try:
                if utc_us(d.test_start) < utc_us(d.train_end) and utc_us(d.train_start) < utc_us(d.test_end):
                    warnings.append("Training and test periods overlap, so results are not out-of-sample.")
                elif utc_us(d.test_start) < utc_us(d.train_start):
                    warnings.append("The test period is before the training period (look-ahead in time).")
            except ValueError:
                pass
        else:
            overlap = set(d.train_files) & set(d.test_files)
            if overlap:
                warnings.append(
                    "Files used for both training and testing, so results are not out-of-sample: "
                    + ", ".join(sorted(overlap))
                )
        if self.eval.episodes < 100:
            warnings.append("Fewer than 100 evaluation episodes give wide confidence intervals.")
        return warnings
