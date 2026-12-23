"""Stage 1 -> stage 2 contract: the 60-number frame, its channels, and the layered history (D12, D20).

Pure numpy: no simulator, no torch, so it runs and is tested anywhere.
Every stage 2 model reads its input through this one file, in training and on the robot.

Decided (23 Nov): averages start with option C (zeros + bias correction, s / (1 - a^n)).
Open (user): what the raw frames older than the first one hold -> raw_fill() below.
Fade lengths are chosen by experiment (D21): fixed pairs, theory T*, a bank, or learned a.
"""
import numpy as np
from scipy.signal import lfilter

DT = 0.02      # one frame every 20 ms (50 Hz), set by the evaluator
FRAME = 60     # numbers per frame, fixed by the evaluator

# Where each part sits in the frame (Note 3 section 1).
SLICES = {
    "cmd":         slice(0, 3),    # forward, sideways, turn command (m/s, m/s, rad/s)
    "gyro":        slice(3, 6),    # body turn rate, x0.25
    "gravity":     slice(6, 9),    # unit vector "down", in the body frame
    "q":           slice(9, 25),   # 16 joint angles minus the standing pose (wheel angles zeroed)
    "qdot":        slice(25, 41),  # 16 joint speeds, x0.05
    "last_action": slice(41, 57),  # what the policy sent on the last tick
    "pose_cmd":    slice(57, 60),  # height, pitch, roll command
}
CMD_COLS = list(range(0, 3)) + list(range(57, 60))

FADE_BANK_S = tuple(0.1 * 2 ** i for i in range(7))   # fade method B: 0.1 ... 6.4 s


FILL_STATS = {"mean": None, "std": None, "rng": np.random.default_rng()}


def set_fill_stats(mean, std, seed=None):
    """Channel mean and std of TRAINING frames (saved in the checkpoint, loaded again on the robot)."""
    FILL_STATS.update(mean=np.asarray(mean, dtype=np.float64), std=np.asarray(std, dtype=np.float64),
                      rng=np.random.default_rng(seed))


def raw_fill(first_frame, depth):
    """Start of an episode: return the (depth, C) buffer, oldest row first, newest row = first_frame.

    DECIDED 23 Nov (user): random Gaussian frames at the scale of real ones, N(mean, std) of the training
    frames, always paired with the mask (use_mask=True), so the network knows which rows are fake.
    """
    first = np.asarray(first_frame, dtype=np.float64)
    m = FILL_STATS["mean"] if FILL_STATS["mean"] is not None else np.zeros_like(first)
    s = FILL_STATS["std"] if FILL_STATS["std"] is not None else np.ones_like(first)
    buf = FILL_STATS["rng"].normal(m, s, (depth, len(first)))
    buf[-1] = first
    return buf


def _checked(buf, first, depth):
    """raw_fill's contract: (depth, C), newest row = the first frame."""
    if buf is None:
        raise NotImplementedError("raw_fill() is the open choice (code choice 1): see sense.py")
    buf = np.asarray(buf, dtype=np.float64).reshape(depth, -1)
    if not np.allclose(buf[-1], first):
        raise ValueError("raw_fill(): the newest row must be the first frame")
    return buf


# ----------------------------------------------------------------------------- channels
# Physics constants for H4 (E13 values; collect.py stores the driver's real ones with the data).
PHYS = dict(kp_calf=40.0, kd_calf=1.0, scale_calf=0.25, kd_wheel=0.5, scale_wheel=5.0,
            r_wheel=0.086, wheel_stall=14.0, wheel_noload=45.0)
KNEE, WHEEL = [2, 6, 10, 14], [3, 7, 11, 15]
N_PHYS = 14


def roll_atan2(g):
    """Roll from the gravity vector (..., 3), "down" = (0, 0, -1) when level (R3.3, inputs C10).

    With ZYX angles g = (sin th, -sin ph cos th, -cos ph cos th), so asin(g_y) = asin(sin ph cos th) shrinks the roll
    when pitched (th 20 deg, ph 10 deg -> 9.39 deg). atan2(g_y, -g_z) cancels cos th: exact at any pitch below 90 deg,
    same sign as the old asin(g_y), and it does not need |g| = 1.
    """
    g = np.asarray(g, dtype=np.float64)
    return np.arctan2(g[..., 1], -g[..., 2])


def physics_channels(frames, c=PHYS):
    """H4: quantities the network would otherwise have to rediscover, per frame (T, 14).

    knee torque (PD law, 4) | wheel drive force (speed loop, motor-capped, 4) | rim speed w*r (4) | pitch, roll (2)
    """
    q, qd, a = frames[:, 9:25], frames[:, 25:41] / 0.05, frames[:, 41:57]
    tau_knee = c["kp_calf"] * (c["scale_calf"] * a[:, KNEE] - q[:, KNEE]) - c["kd_calf"] * qd[:, KNEE]
    w = qd[:, WHEEL]
    tau_w = c["kd_wheel"] * (c["scale_wheel"] * a[:, WHEEL] - w)
    cap = np.where(tau_w * w > 0, c["wheel_stall"] * np.clip(1 - np.abs(w) / c["wheel_noload"], 0, 1), c["wheel_stall"])
    f_wheel = np.clip(tau_w, -cap, cap) / c["r_wheel"]
    rim = w * c["r_wheel"]
    g = np.clip(frames[:, 6:9], -1, 1)
    pitch, roll = -np.arcsin(g[:, 0]), roll_atan2(frames[:, 6:9])     # -asin: the E13 2b sign fix
    return np.concatenate([tau_knee, f_wheel, rim, pitch[:, None], roll[:, None]], axis=1)


def frame_channels(frames, use_cmd=True, physics=False, c=PHYS):
    """Frames (T, 60) -> the channels the history is built from (T, C).

    use_cmd=False drops the command and pose command (code choice 2, flag).
    physics=True appends the H4 channels.
    """
    frames = np.asarray(frames, dtype=np.float64).reshape(-1, FRAME)
    x = frames if use_cmd else np.delete(frames, CMD_COLS, axis=1)
    if physics:
        x = np.concatenate([x, physics_channels(frames, c)], axis=1)
    return x


def n_channels(use_cmd=True, physics=False):
    return FRAME - (0 if use_cmd else len(CMD_COLS)) + (N_PHYS if physics else 0)


# ----------------------------------------------------------------------------- history
class LayeredHistory:
    """F1: the newest raw frames. F2: every k-th older frame. F3: running averages that fade.

    Streaming form, as it runs on the robot: reset() once, then push() every 20 ms, then features().
    """

    def __init__(self, n_ch=FRAME, n_raw=10, n_thin=8, thin_every=5, fades_s=(1.0, 3.0),
                 use_count=False, fill=None, use_mask=False):
        self.n_ch, self.n_raw, self.n_thin, self.k = n_ch, n_raw, n_thin, thin_every
        self.depth = n_raw + n_thin * thin_every        # frames kept for F1 + F2 (10 + 40 = 50 = 1 s)
        self.a = np.exp(-DT / np.asarray(fades_s, dtype=np.float64)).reshape(-1)   # fade per tick
        self.use_count, self.use_mask = use_count, use_mask
        self.age = np.asarray(ages(n_raw, n_thin, thin_every))
        self.fill = fill or raw_fill
        self.buf = None                                  # (depth, C), oldest row first
        self.s = None                                    # (n fades, C), raw running sums (start 0)
        self.n = 0                                       # frames seen this episode

    def reset(self, first_frame):
        """Start of an episode. Averages: option C. Raw frames: raw_fill()."""
        x = np.asarray(first_frame, dtype=np.float64)
        self.buf = _checked(self.fill(x, self.depth), x, self.depth)
        self.s = np.zeros((len(self.a), self.n_ch))
        self.n = 0
        self._average(x)                                 # the first frame is frame 1

    def push(self, frame):
        """One new frame arrives (every 20 ms)."""
        x = np.asarray(frame, dtype=np.float64)
        self.buf = np.vstack([self.buf[1:], x])          # drop the oldest, add the newest
        self._average(x)

    def _average(self, x):
        self.s = self.a[:, None] * self.s + (1 - self.a[:, None]) * x       # s <- a*s + (1-a)*x
        self.n += 1

    @property
    def avg(self):
        """Option C: s / (1 - a^n) is the exact weighted mean of the n frames seen."""
        return self.s / (1 - self.a[:, None] ** self.n)

    def features(self):
        """The vector stage 2 reads: F1, then F2, then F3, flattened (then the count, then the mask, if on)."""
        f1 = self.buf[-self.n_raw:]                       # newest n_raw frames (ages n_raw-1 .. 0)
        older = self.buf[:-self.n_raw][::-1]              # the rest, newest first (ages n_raw .. depth-1)
        f2 = older[::self.k][:self.n_thin][::-1]          # every k-th: ages 45, 40, ..., 10
        parts = [f1.ravel(), f2.ravel(), self.avg.ravel()]
        if self.use_count:
            parts.append([min(self.n, self.depth) / self.depth])
        if self.use_mask:                                 # 1 = this F1/F2 row is a real frame, 0 = fill
            parts.append((self.age < self.n).astype(np.float64))
        return np.concatenate(parts)

    @property
    def size(self):
        return (self.n_ch * (self.n_raw + self.n_thin + len(self.a)) + int(self.use_count)
                + (self.n_raw + self.n_thin) * int(self.use_mask))                         # 60 * 20 = 1,200


def ages(n_raw=10, n_thin=8, thin_every=5):
    """Age in frames of every F1 and F2 row, in feature order (for attention tokens and memory profiles)."""
    f1 = list(range(n_raw - 1, -1, -1))
    f2 = [n_raw + thin_every * i for i in range(n_thin)][::-1]
    return f1 + f2


def history_features(x, n_raw=10, n_thin=8, thin_every=5, fades_s=(1.0, 3.0), use_count=False, fill=None,
                     use_mask=False):
    """Batch form of LayeredHistory for one whole episode: x (T, C) -> features (T, size).

    Gives exactly what streaming reset() + push() + features() gives at every step (tests/test_sense.py).
    """
    x = np.asarray(x, dtype=np.float64)
    T, C = x.shape
    depth = n_raw + n_thin * thin_every
    pad = _checked((fill or raw_fill)(x[0], depth), x[0], depth)
    full = np.concatenate([pad[:-1], x], axis=0)          # row (depth-1) + t is frame t
    age = np.asarray(ages(n_raw, n_thin, thin_every))
    rows = (depth - 1) + np.arange(T)[:, None] - age[None, :]   # (T, n_raw + n_thin)
    f12 = full[rows].reshape(T, -1)
    a = np.exp(-DT / np.asarray(fades_s, dtype=np.float64)).reshape(-1)
    n = np.arange(1, T + 1)[:, None]
    f3 = [lfilter([1 - ai], [1, -ai], x, axis=0) / (1 - ai ** n) for ai in a]   # option C, every step
    parts = [f12, np.stack(f3, axis=1).reshape(T, -1)]
    if use_count:
        parts.append((np.minimum(n, depth) / depth).astype(np.float64))
    if use_mask:
        parts.append((age[None, :] < n).astype(np.float64))
    return np.concatenate(parts, axis=1)


def layer_columns(n_ch, n_raw=10, n_thin=8, n_fades=2, use_count=False, use_mask=False):
    """Column index ranges of F1, F2, F3 (and count, mask) in the feature vector: for ablation and permutation."""
    a = n_ch * n_raw
    b = a + n_ch * n_thin
    c = b + n_ch * n_fades
    cols = {"F1": np.arange(0, a), "F2": np.arange(a, b), "F3": np.arange(b, c)}
    if use_count:
        cols["count"] = np.array([c])
        c += 1
    if use_mask:
        cols["mask"] = np.arange(c, c + n_raw + n_thin)
    return cols


# ----------------------------------------------------------------------------- start fills to compare (s2-code thread)
def fill_copies(first, depth):
    """The evaluator's default (eval_policy_dhav1w.py:179): the robot 'stood like this' for a second."""
    return np.tile(first, (depth, 1))


def fill_zeros(first, depth):
    """Zeros: pretends nothing; pair it with use_count or use_mask so the network knows they are fake."""
    b = np.zeros((depth, len(first)))
    b[-1] = first
    return b


def fill_random(mean, std, rng):
    """Random frames at the scale of real ones, N(mean, std) from TRAINING episodes; pair with count or mask."""
    def fill(first, depth):
        b = rng.normal(mean, std, (depth, len(first)))
        b[-1] = first
        return b
    return fill


def fill_mean(mean):
    """zero_after_norm (R1.3): fill rows = the TRAINING channel mean, so (x - mean) / std is exactly 0 on them when the
    same mean scales the input. A linear layer then adds nothing for a fake row; pair it with use_mask=True.
    features.normalise() also sets fill entries to exactly 0 by the mask, so a scaler fitted elsewhere stays exact."""
    m = np.asarray(mean, dtype=np.float64)

    def fill(first, depth):
        b = np.tile(m, (depth, 1))
        b[-1] = first
        return b
    return fill


def fill_norm_zero(first, depth):
    """FILLS["zero_after_norm"]: fill_mean() with the mean from set_fill_stats(). No silent zeros: needs the stats."""
    if FILL_STATS["mean"] is None:
        raise ValueError("zero_after_norm fill needs the training mean: set_fill_stats() or fill_mean(mean)")
    return fill_mean(FILL_STATS["mean"])(first, depth)


FILLS = {"copies": fill_copies, "zeros": fill_zeros, "zero_after_norm": fill_norm_zero}


def episode_started(policy_history, tol=1e-6):
    """The organisers' evaluator never resets the policy between rollouts, but it fills ITS history with copies of
    the first frame at a reset (eval_policy_dhav1w.py:179). policy_history: (H, frame) -> True on the first tick."""
    h = np.asarray(policy_history, dtype=np.float64)
    return bool(len(h) > 1 and np.all(np.abs(h - h[-1]) < tol))
