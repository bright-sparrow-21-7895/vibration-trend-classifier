# Vibration Trend Classifier

A binned change-point classifier for vibration amplitude series, built
for make.fun's
["Vibration Trend Classification and Onset Estimation"](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
bounty ($20 in USDC).

## What it does

Given a series of timestamps (elapsed days) and vibration amplitudes,
`main.py` classifies the trend and estimates when it started:

- `sustained_rise` — the baseline keeps rising through the end
- `step_stable` — the baseline moves to a persistent higher plateau
- `spike_recovery` — a multi-day elevation peaks, then recovers toward
  the earlier baseline
- `no_change` — the baseline stays essentially unchanged; temporary
  effects alone (restart transients, glitches, operating-level cycles,
  inactive periods) do not count as changes
- `insufficient_data` — too few active readings, too short an active
  span, or a clear departure only at the very end (rules A/B/C)

## How it works

All analysis is in log space, because amplitudes span orders of
magnitude and changes are multiplicative:

1. **Separate active from inactive readings.** Inactive periods log a
   tight cluster of very low floor values. The largest gap in the
   sorted log values marks the split (falling back to a tight bottom
   cluster); without a clear split every reading counts as active.
2. **Sliding-window medians.** Window medians of log values over 11
   consecutive active readings smooth out daily/weekly cycles,
   recurring operating levels, isolated glitches, and brief restart
   transients.
3. **Baseline and threshold.** The baseline is the 25th percentile of
   the first half of window levels; the departure threshold is the
   larger of 0.16 log units and 0.6x the baseline spread, capped at
   0.35, so noisy or cyclic baselines need a bigger departure to
   count, while a very large step cannot inflate the threshold.
4. **Change confirmation.** A change needs 3 consecutive windows above
   the threshold, at least 6 pre-onset readings spanning 10 days, and
   at least 7 post-onset readings spanning 14 days — otherwise the
   case is `insufficient_data` (including the end-of-series rule C).
5. **Onset.** A step/kink model fit around the crossing (free local
   pre-change level, then either a flat plateau or a linear rise)
   places the onset; the lowest-SSE fit wins.
6. **Shape.** A peak well above a recovered end level is a spike; an
   end level still elevated with a positive late post-onset slope
   (fitted over the last 60% of post-onset windows, so a step's
   finite ramp does not count) is a sustained rise; an elevated but
   flat end level is a step.

## Running it

Python 3.13, standard library only.

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output \
  python3 main.py
```

Each `<id>.in` file (one UTF-8 JSON line with `timestamps` and
`values`) produces a matching `<id>.out` file with one JSON line
holding `label` and `onset_time` (`null` when there is no change).
A single case runs in well under the 1.2 second time cap, even at
30,000 readings.

## Local check

The 8 public examples in the kit all pass the official checker
(labels correct, onsets within tolerance):

| case | label | onset |
| --- | --- | --- |
| dev-1 | sustained_rise | 41.27 (ref 42.09) |
| dev-2 | no_change | — |
| dev-3 | insufficient_data | — |
| dev-4 | step_stable | 74.0255 (ref 74.09) |
| dev-5 | no_change | — |
| dev-6 | step_stable | 50.95 (ref 50.99) |
| dev-7 | spike_recovery | 38.4861 (ref 38.99) |
| dev-8 | no_change | — |

## License

MIT — see `LICENSE`.
