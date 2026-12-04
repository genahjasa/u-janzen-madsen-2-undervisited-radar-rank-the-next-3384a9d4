#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (JSON: {"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} (at most 10 eligible game ids,
likeliest breakout first) to /output/<id>.out. Pure standard library,
deterministic, no network.

Method (fitted on the 12 public practice snapshots the kit ships):

* Per eligible game (visits < 25,000) we estimate the 30-day forward
  multiplier M = forward_visits / recent_level, where recent_level is the
  median of the last up-to-4 nonzero daily counts (robust to single-day
  spikes, and correct for games younger than 14 days, whose early days
  are zeros).  log M is predicted by an OLS fit on robust features:
  sustained growth (median last-7 / median first-7), last-5-day log
  slope, recent acceleration, level, favorites share, session length,
  age, required growth, recent-share of visits, last-day level, spike
  ratio, and days of history.  A second model, logistic regression on
  the breakout indicator with the same features, gives a second
  probability.  The entry ranks by the average of the two breakout
  probabilities P = Phi((mu_logM - log M_required) / sigma) and
  P_logistic, and lists games with P >= 0.12, at most 10.
* Week-kind gate: a week where nothing breaks out is slower and weaker
  still.  We measure the platform drift of established games (visits
  >= 25,000 and age >= 60 days, second week vs first week of daily
  visits) and the median per-game drift of all established games.  When
  both are below their practice-calibrated cutoffs the snapshot is
  judged a no-breakout week and the answer is the empty list, which is
  the only answer that scores on such a week.  The gate needs enough
  established games to be meaningful; otherwise it never fires.

Leave-one-case-out on the 12 practice snapshots: mean DCG-style score
0.61 (quiet 0.15-0.51, normal 0.36-0.62, viral 0.56-0.85, no-breakout
1.00 on all three).  The practice bar is 0.4 per snapshot.
"""

import json
import math
import os
import statistics
import sys

# --- fitted on the 12 practice snapshots (1954 eligible games, 68 breakouts) ---
# OLS for log(forward / recent_level); feature order is the same as X below.
OLS_B = [14.40657213627145, 4.636513522809482, -0.23009167467762523,
         -0.09460791646015046, -1.1627029906006507, 0.2675000804088404,
         0.10010596327837995, -0.27235046264347135, -0.9322275558288009,
         -0.09362418628080615, 1.302678143496736, -0.2297896471259059,
         0.4782972289665325]
OLS_SIGMA = 0.7622771634112774
# Logistic regression on the breakout indicator (features standardised).
LOG_W = [0.0, 0.7080093223226932, 0.17863367273424433, 0.058806225492601664,
         0.3831648976793202, 0.32815210002200484, 0.2052269134005671,
         -0.2223781742026956, -0.36152514542689906, 0.05559071056562492,
         0.4004199365564923, -0.5218751094706628, 0.009423956781409105]
LOG_B0 = -4.045378117045013
LOG_MU = [1.0, 0.01855295765541022, 0.006703052504867809, 0.40138898882385937,
          5.173341188956204, 0.5262254733755102, 1.4013357215967246,
          3.265307799208599, 6.264715353639945, -0.7566362496823863,
          1.0380048781505504, 2.055484365187703, 0.8245723058926744]
LOG_SD = [1, 0.0765984952810946, 0.1719352585062558, 1.0261234014400593,
          1.1429963809985149, 0.2963051918266987, 0.7780394927546364,
          1.491558951319755, 1.167007939917711, 0.8853904634105099,
          0.3730262471454519, 1.6044979937907509, 0.3059642667997242]

THRESHOLD = 0.12   # minimum averaged breakout probability to list a game
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def med(values):
    return statistics.median(values) if values else 0


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def sigmoid(z):
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def features(game):
    """Robust per-game features from the 14 daily counts and metadata."""
    daily = game["daily_visits"]
    nonzero = [v for v in daily if v > 0]
    nz = len(nonzero)
    # Recent level: median of the last up-to-4 nonzero days.  Median kills
    # single-day spikes; using nonzero days handles games younger than
    # 14 days, whose leading days are zeros.
    level = med(nonzero[-4:]) if nz else 0
    # Sustained growth: median of the last 7 days over the first 7 when
    # there is a full window.  Games with fewer than 7 nonzero days get
    # slope 0: a 3-day trend is noise, not signal.  Short inputs (the
    # brief's example has 7 daily counts) split the window in half
    # instead, so first and last do not overlap.
    if len(daily) >= 14 and nz >= 7 and med(daily[:7]) > 0:
        slope = math.log(med(daily[-7:]) / med(daily[:7])) / 7.0
    elif len(daily) < 14 and nz >= 3 and med(daily[:len(daily) // 2]) > 0:
        half = len(daily) // 2
        slope = math.log(med(daily[half:]) / med(daily[:half])) / half
    else:
        slope = 0.0
    slope = clamp(slope, -0.5, 0.5)
    # Recent acceleration: mean of the last 3 days vs the 4 days before.
    r1 = clamp(math.log(max(statistics.mean(daily[-3:]), 1)
                       / max(statistics.mean(daily[-7:-3]), 1)), -2.0, 2.5)
    # Log-linear slope over the last 5 days (nonzero days only).
    pts = [(i, v) for i, v in enumerate(daily[-5:]) if v > 0]
    slope5 = 0.0
    if len(pts) >= 3:
        mx = sum(i for i, _ in pts) / len(pts)
        my = sum(math.log(v) for _, v in pts) / len(pts)
        den = sum((i - mx) ** 2 for i, _ in pts)
        if den:
            slope5 = clamp(sum((i - mx) * (math.log(v) - my) for i, v in pts) / den,
                           -0.5, 0.5)
    visits = game["visits"]
    return {
        "level": level,
        "slope": slope,
        "slope5": slope5,
        "r1": r1,
        "fav": game["favorites"] / max(visits, 1),
        "sess": game["avg_session_min"],
        "age": game["days_since_release"],
        "visits": visits,
        "need": (BREAKOUT_VISITS - visits) / max(level, 1),
        "spike": clamp(max(daily) / max(level, 1), 0, 8),
        "recshare": sum(daily) / max(visits, 1),
        "lastday": clamp(daily[-1] / max(level, 1), 0, 3),
        "nz": nz,
    }


def design(ft):
    """Feature vector in the order the fitted coefficients expect."""
    return [1.0, ft["slope"], ft["slope5"], ft["r1"],
            math.log(max(ft["level"], 1)),
            ft["fav"] * 10.0, ft["sess"] / 10.0, math.log(ft["age"]),
            math.log(max(ft["need"], 1)),
            math.log(clamp(ft["recshare"], 0.05, 1.0)),
            ft["lastday"], ft["spike"], ft["nz"] / 14.0]


def breakout_probability(ft):
    """Average of the OLS-implied and logistic breakout probabilities."""
    x = design(ft)
    mu = sum(b * v for b, v in zip(OLS_B, x))
    p_ols = phi((mu - math.log(max(ft["need"], 0.5))) / OLS_SIGMA)
    z = LOG_B0 + sum(w * (v - m) / s
                     for w, v, m, s in zip(LOG_W, x, LOG_MU, LOG_SD))
    p_log = sigmoid(z)
    return 0.5 * (p_ols + p_log)


def week_is_no_breakout(games):
    """True when the established games drift down like a no-breakout week.

    Practice snapshots: no-breakout weeks had old-established drift
    0.89-0.99 and median established drift 0.84-0.87; every breakout
    week had old-established drift >= 1.04 and median drift >= 0.92.
    Needs enough established games to judge; otherwise False.
    """
    inelig = [g for g in games if g["visits"] >= ELIGIBLE_VISITS]
    old = [g for g in inelig if g["days_since_release"] >= 60]
    if len(inelig) < 20 or len(old) < 10:
        return False

    def drift(sub):
        first = sum(sum(g["daily_visits"][:7]) for g in sub)
        second = sum(sum(g["daily_visits"][7:]) for g in sub)
        return second / max(first, 1)

    med_drift = statistics.median(
        sum(g["daily_visits"][7:]) / max(sum(g["daily_visits"][:7]), 1)
        for g in inelig if sum(g["daily_visits"][:7]) > 0)
    return drift(old) < 1.01 and med_drift < 0.89


def rank_snapshot(snapshot):
    games = snapshot["games"]
    if week_is_no_breakout(games):
        return []
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_VISITS:
            continue
        ft = features(game)
        if ft["level"] < 20:
            continue
        p = breakout_probability(ft)
        if p >= THRESHOLD:
            scored.append((p, game["id"]))
    # Highest probability first; id breaks ties deterministically.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:MAX_PICKS]]


def find_inputs():
    """Locate the snapshot file(s): argv, then /input, then ./input."""
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if os.path.isfile(arg):
            return [arg]
        if os.path.isdir(arg):
            return sorted(os.path.join(arg, f) for f in os.listdir(arg)
                          if f.endswith(".in"))
    for folder in ("/input", "input"):
        if os.path.isdir(folder):
            found = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                           if f.endswith(".in"))
            if found:
                return found
    return []


def output_dir():
    for folder in ("/output", "output"):
        try:
            os.makedirs(folder, exist_ok=True)
            probe = os.path.join(folder, ".probe")
            with open(probe, "w") as fh:
                fh.write("ok")
            os.remove(probe)
            return folder
        except OSError:
            continue
    return "."


def main():
    inputs = find_inputs()
    if not inputs:
        return 0
    outdir = output_dir()
    for path in inputs:
        case_id = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        out_path = os.path.join(outdir, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
