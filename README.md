# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/genahjasa/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/genahjasa/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for [make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500 in USDC). It reads one snapshot of Roblox game records and writes a ranked shortlist of the under-25,000-visit games most likely to pass 100,000 visits within the next 30 days.

## How it works

`main.py` (Python 3.13, pure standard library, deterministic, no network) scores every eligible game with two models fitted on the kit's 12 public practice snapshots, then averages them:

1. **Forward-multiplier model (OLS).** For each game it estimates `log M`, where `M = forward 30-day visits / recent level`. The recent level is the median of the last up-to-4 nonzero daily counts, which rejects single-day spikes and handles games younger than 14 days (leading zeros). Features: sustained growth (median last-7 / median first-7 daily visits), last-5-day log slope, recent acceleration, level, favorites share, session length, age, required growth to 100k, recent-share of visits, last-day level, spike ratio, and days of history.
2. **Breakout classifier (logistic regression)** on the same features, fitted directly on the breakout indicator.

A game is listed when the averaged breakout probability is at least 0.12, at most 10 games, likeliest first.

**No-breakout weeks:** the entry also measures the platform drift of established games (≥25,000 visits, age ≥60 days). On the practice snapshots, weeks where nothing broke out drifted at 0.89–0.99 (median 0.84–0.87) while every breakout week drifted at ≥1.04 (median ≥0.92). When both drift measures sit below their cutoffs, the entry answers with the empty list — the only answer that scores on such a week.

## Run

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py <file.in>  # or a single snapshot file / input directory
```

## Practice results (leave-one-case-out, DCG-style score, bar 0.4)

Mean 0.62 across the 13 public examples (10 of 13 pass their bar): quiet weeks 0.17–0.49, normal weeks 0.36–0.51, viral weeks 0.63–0.85, and 1.00 on all three no-breakout weeks and on the brief's example. Leave-one-case-out mean on the 12 practice snapshots is 0.61. Each case runs in well under the 2-second cap (about 0.1–0.3 s locally).

## License

MIT. See [LICENSE](LICENSE).
