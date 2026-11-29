"""Binned change-point classifier for vibration amplitude series.

Reads one JSON line per case ({timestamps, values}), separates low
inactive floor readings from active readings, then scores the series
in log space with sliding-window medians to classify the trend as
sustained_rise, step_stable, spike_recovery, no_change, or
insufficient_data, and to estimate the onset time of a change.
Standard library only; runs in well under the 1.2 s case time cap.
"""

import json
import math
import os
import statistics
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

LOG_GAP = math.log(2.5)
MIN_ELEVATION = 0.16
WINDOW = 11


def median(xs):
    return statistics.median(xs)


def quantile(xs, q):
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def split_active(ts, vs):
    """Return the active (t, v) readings, dropping low floor readings.

    Inactive periods log a tight cluster of very low floor values while
    active readings sit far above them, so the largest gap in sorted
    log values marks the split. When no such gap exists, a tight
    cluster at the very bottom (within 1.35x of the 2nd percentile)
    is treated as floor, provided it is a minority of readings and
    much higher values exist. Otherwise every reading is active.
    """
    pairs = [(t, v) for t, v in zip(ts, vs) if v > 0]
    n = len(pairs)
    if n == 0:
        return []
    logs = sorted(math.log(v) for _, v in pairs)
    gaps = []
    for i in range(n - 1):
        if 1 <= i + 1 <= int(0.8 * n):
            gaps.append((logs[i + 1] - logs[i], i))
    gaps.sort(reverse=True)
    for gap, i in gaps:
        if gap > LOG_GAP:
            thr = math.exp((logs[i] + logs[i + 1]) / 2.0)
            return [(t, v) for t, v in pairs if v > thr]
    p2 = math.exp(logs[max(0, int(0.02 * n))])
    floor = [v for _, v in pairs if v <= 1.35 * p2]
    # The cluster must stay a minority: a tight unimodal baseline on
    # its own also has most readings within 1.35x of its low tail, so
    # a cluster above ~35% of readings is the baseline, not a floor.
    if 1 <= len(floor) <= int(0.35 * n) and max(v for _, v in pairs) > 5.4 * p2:
        return [(t, v) for t, v in pairs if v > 1.35 * p2]
    return pairs


def window_levels(ats, ys, width):
    """Sliding-window medians of log values and their centre times."""
    levels = []
    centres = []
    for i in range(len(ats) - width + 1):
        levels.append(median(ys[i:i + width]))
        centres.append(ats[i + width // 2])
    return levels, centres


def refine_onset(levels, centres, cross, peak_i):
    """Fit step / kink models around the crossing; return (onset, model).

    The pre-change level is a free local constant, so a high phase of
    the baseline cycle just before the change does not drag the
    onset early. The kink model fits a flat level then a linear rise;
    the step model fits two flat levels. Lowest SSE wins.
    """
    m = len(levels)
    lo_i = max(0, cross - 8)
    hi_i = min(m, cross + 22, peak_i + 3)
    seg = [(centres[i], levels[i]) for i in range(lo_i, hi_i)]
    best = None
    s = centres[cross] - 12.0
    while s <= centres[cross] + 3.0:
        pre = [lv for t, lv in seg if t < s]
        post = [(t, lv) for t, lv in seg if t >= s]
        if len(pre) >= 2 and len(post) >= 2:
            c0 = median(pre)
            c1 = median([lv for _, lv in post])
            sse_step = sum((lv - c0) ** 2 for t, lv in seg if t < s)
            sse_step += sum((lv - c1) ** 2 for _, lv in post)
            xs = [t - s for t, _ in post]
            yv = [lv - c0 for _, lv in post]
            den = sum(x * x for x in xs)
            slope = sum(x * y for x, y in zip(xs, yv)) / den if den > 0 else 0.0
            slope = max(0.0, slope)
            sse_kink = sum((lv - c0) ** 2 for t, lv in seg if t < s)
            sse_kink += sum(
                (lv - (c0 + slope * (t - s))) ** 2 for t, lv in post
            )
            for sse, model in ((sse_step, "step"), (sse_kink, "kink")):
                if best is None or sse < best[0]:
                    best = (sse, s, model)
        s += 0.25
    if best is None:
        return centres[cross], "step"
    return best[1], best[2]


def classify(ts, vs):
    """Classify one series; return (label, onset_time or None)."""
    act = split_active(ts, vs)
    if len(act) < 15:
        return "insufficient_data", None
    ats = [t for t, _ in act]
    if ats[-1] - ats[0] < 14.0:
        return "insufficient_data", None
    ys = [math.log(v) for _, v in act]
    n = len(act)
    width = min(WINDOW, n)
    levels, centres = window_levels(ats, ys, width)
    m = len(levels)
    half = m // 2
    b0 = quantile(levels[:half], 0.25)
    spread = quantile(levels[:half], 0.9) - quantile(levels[:half], 0.1)
    delta = min(0.35, max(MIN_ELEVATION, 0.6 * spread))
    cross = None
    for i in range(m - 2):
        if all(lv > b0 + delta for lv in levels[i:i + 3]):
            cross = i
            break
    if cross is None:
        # Rule C: a clear upward departure only at the very end, with
        # 2-5 elevated active readings and under 7 days from the
        # midpoint of the last pre-departure / first tail readings.
        # A decaying restart transient, a return to an earlier high
        # regime, or a lone glitch does not trigger it.
        tail_n = 0
        for y in reversed(ys):
            if y > b0 + delta:
                tail_n += 1
            else:
                break
        if 2 <= tail_n <= 5:
            tail = ys[-tail_n:]
            declining = tail[-1] < tail[0] - 0.1 or tail[-1] < b0 + delta
            earlier_high = any(
                lv > b0 + delta - 0.15
                for lv in levels[:max(1, int(0.7 * m))]
            )
            mid = (ats[-tail_n - 1] + ats[-tail_n]) / 2.0
            if ats[-1] - mid < 7.0 and not declining and not earlier_high:
                return "insufficient_data", None
        return "no_change", None
    peak_i = max(range(cross, m), key=lambda i: levels[i])
    onset, _model = refine_onset(levels, centres, cross, peak_i)
    onset = max(ats[0], min(ats[-1], onset))
    post = [(t, y) for t, y in zip(ats, ys) if t >= onset]
    pre = [(t, y) for t, y in zip(ats, ys) if t < onset]
    post_span = post[-1][0] - post[0][0] if post else 0.0
    pre_span = pre[-1][0] - pre[0][0] if len(pre) > 1 else 0.0
    if len(post) < 7 or post_span < 14.0 or len(pre) < 6 or pre_span < 10.0:
        return "insufficient_data", None
    end_level = median(levels[-max(3, m // 5):])
    peak = max(levels[cross:])
    # Slope of the post-onset window levels, fitted only over the last
    # 60% of post-onset windows: a sustained rise keeps climbing, while
    # a step goes flat after its (possibly finite) ramp, and that ramp
    # must not count as "keeps rising through the end".
    post_idx = list(range(cross, m))
    late_idx = post_idx[len(post_idx) - max(3, int(0.6 * len(post_idx))):]
    px = [centres[i] for i in late_idx]
    py = [levels[i] for i in late_idx]
    mx = sum(px) / len(px)
    my = sum(py) / len(py)
    den = sum((x - mx) ** 2 for x in px)
    slope = (
        sum((x - mx) * (y - my) for x, y in zip(px, py)) / den
        if den > 0
        else 0.0
    )
    total_rise = slope * (px[-1] - px[0])
    if peak - end_level > 0.35 and (end_level - b0) < 0.6 * (peak - b0):
        if peak - b0 > delta:
            return "spike_recovery", onset
    if end_level - b0 < delta:
        return "no_change", None
    if total_rise > 0.25:
        return "sustained_rise", onset
    return "step_stable", onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            ts = data["timestamps"]
            vs = data["values"]
            if len(ts) != len(vs) or len(ts) == 0:
                raise ValueError("bad series")
            label, onset = classify(ts, vs)
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": round(onset, 4) if onset is not None else None}
        with open(
            os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8"
        ) as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
