# Undervisited Radar — v1

Conservative predictor for the make.fun bounty "Undervisited Radar: Rank
the Next Roblox Breakout". Node 22, standard library only, no randomness,
no clock, no network — the same input always produces the same bytes.

## How it works

For each snapshot (`{"snapshot_date": ..., "games": [...]}`) it considers
only games with `visits < 25,000`. Full-history games need two complete
7-day windows (`daily_visits` length 14 and `days_since_release >= 14`);
the 7-day dev format (ex1) is handled by a separate short path.

1. **Pulse capping** — an isolated one-day spike (a day worth more than 4x
   its larger neighbour, next day back down) is capped at 2x that larger
   neighbour (floor 1).
2. **Gate 1 (trend)** — Theil–Sen slope of log1p daily visits, shrunk
   toward the snapshot median slope (anchor constrained ≤ 0, so a
   platform-wide drift cannot manufacture candidates), must be > 0, and
   Mann–Kendall tau must be > 0. Shrinkage weights are empirical-Bayes
   from leave-one-day-out jackknife standard errors; the 7-day short
   path uses a self-contained signal-to-noise weight instead.
3. **Gate 2 (persistence)** — median of the last 7 cleaned days must be
   at least 25% above the median of the first 7, and at least 5 of the
   last 7 days must sit above the first-7 median.
4. **Recent-growth gate** — the last-7-day Theil–Sen slope and
   Mann–Kendall tau must also be > 0. A past level shift (for example a
   spike that decayed) must not pass on the full-window slope alone.
5. **Gate 3 (coverage)** — the level is the last-7-day median; the
   shrunk daily log slope is extrapolated 30 days from the window
   midpoint, and predicted new visits / (100,000 − visits) must be
   ≥ 1.0. The slope used is min(shrunk full slope, recent 7-day
   slope), so a decelerating game is scored on its recent rate.
6. **Last-day jump check** — if day 14 is over 2x the median of days
   8–13, the candidate must also pass the gates without day 14.
7. **Ranking** — coverage × quality factor in [0.9, 1.1]. Quality is the
   equal-weight average of the snapshot percentile of the smoothed
   favorites/visits ratio (smoothed toward the qualified pool median)
   and the snapshot percentile of average session length.

Any gate failed, or coverage < 1.0, means score 0. Only positive scores
are output, at most 10, best first (ties: numerically smallest id). An
empty list is the correct answer on a week where nothing breaks out.

## Usage

```sh
MAKEFUN_INPUT_DIR=/path/to/inputs MAKEFUN_OUTPUT_DIR=/path/to/outputs node main.ts
```

Defaults are `/input` and `/output`. Each `*.in` file produces a
corresponding `.out` file containing `{"ranked": [...]}`.

## Validation (own scorer, kit practice set)

92/100, up from v0's 24/100: ex1 1.00, p01–p09 pass except p02, and all
three no-breakout weeks (p10–p12) correctly output empty. Two runs are
byte-identical. Five synthetic stress snapshots behave as designed:
flat → empty, steady growth → the grower only, isolated spike-and-decay
→ empty, end-day spike → empty, platform-wide rise → only the strong
grower. Known gap: p02's one qualified breakout is a noisy series whose
slope is shrunk below the coverage bar.
