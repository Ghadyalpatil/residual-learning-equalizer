"""All Phase 1 parameters and hyperparameters in one place (dataclasses).

Change a number here, not inside the modules. Each run logs `asdict(cfg)` via runlog.log_run.
"""
from dataclasses import dataclass, field


@dataclass
class ChannelCfg:
    loss_db: float = 12.0     # insertion loss at Nyquist (dB). Plan set: 7, 12, 16, 21
    osr: int = 32             # oversampling used only to build the pulse response
    span_ui: int = 64         # pulse-response length (UI) before truncation
    delay_ui: int = 10        # bulk delay so the response is causal (UI)
    pre_mix: float = 0.05     # 0 = minimum phase (no precursor) .. 1 = zero phase (symmetric). Gives some precursor ISI
    skew_ui: float = 0.0      # sampling-phase offset in UI (0.01 = "1% skew")
    nl_a: float = 0.0         # TX level compression: tx = s*(1 - nl_a*(s/3)^2). 0 = linear channel
    n_taps: int = 32          # symbol-rate channel taps kept


@dataclass
class FfeDfeCfg:
    ffe_taps: int = 24        # plan: FFE(24)
    ffe_pre: int = 8          # taps looking at future samples (precursor side)
    dfe_taps: int = 5         # plan: DFE(5)


@dataclass
class ModelCfg:
    past: int = 4             # y[n-past .. n-1] fed to the NN
    future: int = 4           # y[n+1 .. n+future] fed to the NN (needs pipeline latency, not a feedback loop)
    width: int = 16           # hidden width
    depth: int = 2            # number of residual blocks (K)
    n_margin: int = 2         # margin features from y[n-1..n-n_margin] (0 = off); see make_inputs
    bits_w: int = 0           # weight/bias bits (0 = float). Per-layer power-of-two scale
    bits_a: int = 0           # activation bits (0 = float). Fixed ranges, see model.py
    act: str = "hardtanh"     # piecewise-linear -> cheap in RTL
    # window = past + 1 + future = 9 inputs


@dataclass
class TrainCfg:
    seed: int = 0
    steps: int = 3000
    batch_streams: int = 64   # B parallel symbol streams per step
    stream_len: int = 128     # T symbols per stream  -> 8192 training windows per step
    lr: float = 3e-3
    lr_final: float = 3e-4    # cosine decay target
    weight_decay: float = 0.0
    snr_db: float = 22.0      # SNR at the equalizer input during training
    device: str = "cpu"
    guard: int = 48           # symbols discarded at each stream end (filter transients)
    hard_weight: float = 0.0  # extra loss weight on 'shaky' samples (0 = plain MSE)
    shaky_margin: float = 0.3 # shaky = baseline y within this distance of a decision threshold (-2, 0, +2)


@dataclass
class EvalCfg:
    seed: int = 1234          # different from training seed
    n_streams: int = 256
    stream_len: int = 1000    # 256k symbols per SNR point
    snr_db: tuple = (16.0, 18.0, 20.0, 22.0, 24.0, 26.0)


@dataclass
class Cfg:
    channel: ChannelCfg = field(default_factory=ChannelCfg)
    ffe: FfeDfeCfg = field(default_factory=FfeDfeCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
