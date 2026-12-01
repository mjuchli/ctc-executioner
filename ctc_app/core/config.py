"""Run configuration.

Every setting the UI exposes lives here, with a help text that the UI shows
as a tooltip. A config is saved with every run so results can be traced back
to exactly the settings that produced them.
"""

import json
from dataclasses import asdict, dataclass, field, fields


def setting(default, help, **meta):
    """A config field with UI metadata (help text, min/max, step, choices)."""
    if isinstance(default, list):
        return field(default_factory=lambda: list(default), metadata={"help": help, **meta})
    return field(default=default, metadata={"help": help, **meta})


@dataclass
class DataConfig:
    folder: str = setting("data/events", "Folder with order book event files (.tsv).")
    train_files: list = setting([], "Files the agent trains on.")
    test_files: list = setting(
        [], "Files used for evaluation. Keep them separate from the training files to measure out-of-sample performance."
    )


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
    level_min: int = setting(
        -50,
        "Lowest selectable price level. Limit prices are set in levels of $0.10 relative to the best price on "
        "your own side, positive = more aggressive: a sell at level L is placed at best ask − L × $0.10, a buy at "
        "best bid + L × $0.10. So the lowest level is the most passive price.",
        min=-500, max=0,
    )
    level_max: int = setting(
        50,
        "Highest selectable price level, the most aggressive price (sell: ask − level × $0.10, buy: bid + "
        "level × $0.10). To cross the spread with a limit order, it must exceed spread / $0.10.",
        min=0, max=500,
    )
    level_step: int = setting(1, "Spacing of the selectable price levels.", min=1, max=50)
    lookback: int = setting(
        25, "Number of past order book states in the observation.", min=1, max=200
    )
    book_size: int = setting(10, "Order book levels per side in the observation.", min=1, max=100)
    fill_model: str = setting(
        "realistic",
        "How the simulator fills limit orders. realistic: an order fills at book prices only when placed; "
        "while resting it fills at its limit price, and liquidity it used is not reused within the same step. "
        "original: every order book state fills the order as if it had just arrived, at book prices and "
        "reusing the same liquidity. original overstates how well passive orders do.",
        choices=["realistic", "original"],
    )
    reward: str = setting(
        "shortfall",
        "What the agent is rewarded for. shortfall: every fill earns (price − mid at the episode start) × "
        "quantity / inventory (mirrored for buys), so the rewards of an episode add up to its execution quality. "
        "original: legacy reward that pays the average price of all fills again at the end, counting early "
        "fills twice; it teaches the agent to avoid early fills.",
        choices=["shortfall", "original"],
    )


@dataclass
class TrainConfig:
    episodes: int = setting(500, "Number of training episodes.", min=1, max=1_000_000, step=100)
    learning_rate: float = setting(1e-3, "Adam learning rate of the Q-network.", min=1e-6, max=1.0, step=1e-4, decimals=6)
    buffer_size: int = setting(50_000, "Replay buffer size (transitions).", min=100, max=10_000_000, step=1000)
    learning_starts: int = setting(
        100, "Transitions collected with the initial exploration before learning starts.", min=0, max=1_000_000
    )
    batch_size: int = setting(32, "Transitions per gradient step.", min=1, max=4096)
    gamma: float = setting(0.99, "Discount factor for future rewards.", min=0.0, max=1.0, step=0.01, decimals=3)
    tau: float = setting(
        0.01, "Soft update rate of the target network (1.0 = hard copy).", min=0.0, max=1.0, step=0.01, decimals=3
    )
    target_update_interval: int = setting(100, "Steps between target network updates.", min=1, max=1_000_000)
    train_freq: int = setting(1, "Environment steps between gradient updates.", min=1, max=1000)
    gradient_steps: int = setting(1, "Gradient steps per update.", min=1, max=100)
    exploration_fraction: float = setting(
        0.1, "Fraction of the training (by steps) over which epsilon decays from initial to final.",
        min=0.0, max=1.0, step=0.05, decimals=3,
    )
    exploration_initial: float = setting(1.0, "Epsilon at the start: probability of a random action.", min=0.0, max=1.0, step=0.05, decimals=3)
    exploration_final: float = setting(0.05, "Epsilon after the decay.", min=0.0, max=1.0, step=0.01, decimals=3)
    lstm_units: int = setting(512, "Hidden units of the LSTM that reads the order book history.", min=8, max=4096)
    seed: int = setting(0, "Random seed for training (episode sampling, network init, exploration).", min=0, max=2**31 - 1)
    init_model: str = setting(
        "", "Optional model (.zip) to continue training from. Must have been trained with the same environment settings."
    )


@dataclass
class EvalConfig:
    episodes: int = setting(
        200, "Number of evaluation episodes. Every strategy runs on the same episodes.", min=1, max=100_000, step=50
    )
    seed: int = setting(1, "Random seed for picking the evaluation episodes.", min=0, max=2**31 - 1)
    limit_levels: list = setting(
        [0, 5, 10],
        "Baselines that re-place a limit order at a fixed level every step and send the rest as a market order at "
        "the end. Level 0 = at the best ask (sells) / best bid (buys); level 10 = $1.00 more aggressive.",
    )
    include_random: bool = setting(True, "Include a baseline that picks random levels.")


@dataclass
class RunConfig:
    name: str = setting("run", "Name of the run, used in the run folder name.")
    data: DataConfig = field(default_factory=DataConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        def build(cls, values):
            known = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in (values or {}).items() if k in known})

        return RunConfig(
            name=d.get("name", "run"),
            data=build(DataConfig, d.get("data")),
            env=build(EnvConfig, d.get("env")),
            train=build(TrainConfig, d.get("train")),
            eval=build(EvalConfig, d.get("eval")),
        )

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
        if not self.data.train_files:
            problems.append("Select at least one training file.")
        if not self.data.test_files:
            problems.append("Select at least one test file.")
        t = self.train
        if t.exploration_final > t.exploration_initial:
            problems.append("Final epsilon is above initial epsilon.")
        return problems

    def warnings(self):
        """Returns settings that work but make results less trustworthy."""
        warnings = []
        overlap = set(self.data.train_files) & set(self.data.test_files)
        if overlap:
            warnings.append(
                "Files used for both training and testing, so results are not out-of-sample: "
                + ", ".join(sorted(overlap))
            )
        if self.eval.episodes < 100:
            warnings.append("Fewer than 100 evaluation episodes give wide confidence intervals.")
        return warnings
