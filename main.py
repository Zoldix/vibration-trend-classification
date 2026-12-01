#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun program/v1).

Reads every .in file in MAKEFUN_INPUT_DIR (default /input) and writes the
matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Method (deterministic, stdlib only):
  1. Work in log10 space. Separate low "floor" readings (inactive periods)
     from active readings at the largest value gap below the median, and
     accept the split as floor only when the low readings interleave with
     the active ones in time, or the level ratio is extreme, or the active
     span is short, or the low block drifts widely (a floor warm-up).
  2. Rules A/B for insufficient_data come first (active count / span).
  3. Isolated glitches (a reading far from both neighbours) are dropped
     for level estimation but kept for the A/B/C timestamp counts.
  4. Spike: a run of readings whose 3-reading median is elevated, with the
     level before and after the run nearly equal (recovery).
  5. Step vs rise: best single level split, hinge fit (constant + line)
     and two-line fit; a rise keeps climbing after the break, a step does
     not. Onset per type: step = backward walk to the last baseline pair
     at the level midpoint; rise = same walk at 10% of the level change;
     spike = first elevated reading.
  6. Rule C: a clear upward departure only at the very end with 2-5
     elevated readings inside a <7 day window.
  7. Otherwise no_change.
"""
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def med(a):
    s = sorted(a)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def frac_above(a, thr):
    if not a:
        return 0.0
    return sum(1 for x in a if x > thr) / len(a)


def classify(t, v):
    y = [math.log10(x) for x in v]
    n = len(y)

    # ---- 1. floor / active separation -------------------------------
    # Largest value gap; the low side is floor only when the high side
    # still looks like the active baseline (it holds a good share of the
    # readings or of the time span) and the split is corroborated by
    # interleaving in time, an extreme level ratio, or a short active
    # span (rule B territory). A spike's peak or a step's upper level
    # must never be mistaken for the baseline.
    s = sorted(y)
    # largest gap with at least 3 readings on each side: a lone glitch
    # reading can open a wider gap than the floor/active boundary
    best_gap = None
    best_mid = None
    for k in range(n - 1):
        g = s[k + 1] - s[k]
        if g < 0.12:
            continue
        if min(k + 1, n - k - 1) < 3:
            continue
        if best_gap is None or g > best_gap:
            best_gap = g
            best_mid = 0.5 * (s[k] + s[k + 1])
    if best_gap is None:
        act = list(range(n))
    else:
        lo = [j for j in range(n) if y[j] <= best_mid]
        hi = [j for j in range(n) if y[j] > best_mid]
        tlo = [t[j] for j in lo]
        thi = [t[j] for j in hi]
        overlap = min(thi) < max(tlo) and min(tlo) < max(thi)
        lo_c = sum(y[j] for j in lo) / len(lo)
        hi_c = sum(y[j] for j in hi) / len(hi)
        span_hi = max(thi) - min(thi)
        total_span = t[-1] - t[0]
        plausible = (len(hi) >= 0.4 * n or span_hi >= 0.4 * total_span
                     or (span_hi >= 14 and len(hi) >= 15))
        if plausible and (overlap or (hi_c - lo_c) >= 1.2 or span_hi < 14):
            act = hi
        else:
            act = list(range(n))
    ta = [t[j] for j in act]
    ya = [y[j] for j in act]
    na = len(ta)

    # ---- 2. rules A / B (active readings, glitches included) --------
    if na < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14:
        return "insufficient_data", None

    # ---- 3. drop isolated glitches for level estimation -------------
    keep = [True] * na
    for i in range(1, na - 1):
        d1 = ya[i] - ya[i - 1]
        d2 = ya[i] - ya[i + 1]
        if d1 * d2 > 0 and min(abs(d1), abs(d2)) > 0.5:
            keep[i] = False
    tc = [ta[i] for i in range(na) if keep[i]]
    yc = [ya[i] for i in range(na) if keep[i]]
    m = len(yc)

    # robust noise scale from first differences
    dif = [yc[i + 1] - yc[i] for i in range(m - 1)]
    mdif = med(dif)
    mad = med([abs(d - mdif) for d in dif])
    sig = max(1.4826 * mad / math.sqrt(2.0), 0.005)

    # ---- 4. spike: elevated run with recovery -----------------------
    sp = find_spike(tc, yc, sig)
    if sp is not None:
        return sp

    # prefix sums for O(1) segment SSE / linear fits
    P = [0.0] * (m + 1)
    Pt = [0.0] * (m + 1)
    Py = [0.0] * (m + 1)
    Ptt = [0.0] * (m + 1)
    Pty = [0.0] * (m + 1)
    Pyy = [0.0] * (m + 1)
    for j in range(m):
        P[j + 1] = P[j] + 1
        Pt[j + 1] = Pt[j] + tc[j]
        Py[j + 1] = Py[j] + yc[j]
        Ptt[j + 1] = Ptt[j] + tc[j] * tc[j]
        Pty[j + 1] = Pty[j] + tc[j] * yc[j]
        Pyy[j + 1] = Pyy[j] + yc[j] * yc[j]

    def sse_c(a, b):
        cnt = b - a
        s = Py[b] - Py[a]
        ss = Pyy[b] - Pyy[a]
        return ss - s * s / cnt

    def lin(a, b):
        cnt = b - a
        st = Pt[b] - Pt[a]
        sy = Py[b] - Py[a]
        stt = Ptt[b] - Ptt[a]
        sty = Pty[b] - Pty[a]
        syy = Pyy[b] - Pyy[a]
        den = cnt * stt - st * st
        if abs(den) < 1e-12:
            return sse_c(a, b), 0.0
        b1 = (cnt * sty - st * sy) / den
        b0 = (sy - b1 * st) / cnt
        return syy - b0 * sy - b1 * sty, b1

    # ---- 5. best single level split (step model) --------------------
    best_step = None
    best_hinge = None
    best_two = None
    for k in range(6, m - 6):
        sc = sse_c(0, k) + sse_c(k, m)
        if best_step is None or sc < best_step[0]:
            best_step = (sc, k)
        sh = sse_c(0, k) + lin(k, m)[0]
        if best_hinge is None or sh < best_hinge[0]:
            best_hinge = (sh, k)
        s1, sl1 = lin(0, k)
        s2, sl2 = lin(k, m)
        if best_two is None or s1 + s2 < best_two[0]:
            best_two = (s1 + s2, k, sl1, sl2)
    _, ks = best_step
    _, kh = best_hinge
    _, k2, sl1, sl2 = best_two
    pre = yc[:ks]
    post = yc[ks:]
    pre_med = med(pre)
    post_med = med(post)
    dmed = post_med - pre_med

    change = None  # (label, onset)
    if dmed >= max(4 * sig, 0.06):
        # consistency: most readings on the right side of the split level
        mid_level = pre_med + 0.5 * dmed
        if (frac_above(post, mid_level) >= 0.70
                and frac_above(pre, mid_level) <= 0.30):
            post_rise = sl2 * (tc[-1] - tc[k2])
            conc = ((med(post[:max(1, len(post) // 5)]) - pre_med)
                    / (med(yc[int(0.8 * m):]) - pre_med)
                    if med(yc[int(0.8 * m):]) != pre_med else 1.0)
            ratio = best_hinge[0] / best_step[0] if best_step[0] > 0 else 1.0
            # a rise keeps climbing AFTER the level split; a step's
            # plateau is flat there. This catches rises whose early part
            # is hidden in a gap (the split lands at the gap edge, so
            # the concentration metric alone calls them steps).
            post_slope = lin(ks, m)[1]
            post_split_rise = post_slope * (tc[-1] - tc[ks])
            is_rise = ((ratio < 0.6 and post_rise >= max(2 * sig, 0.04)
                        and conc < 0.75)
                       or (post_rise >= max(4 * sig, 0.10) and conc < 0.6)
                       or (post_split_rise >= max(6 * sig, 0.15)
                           and conc < 0.85))
            if is_rise:
                onset = walk_back(tc, yc, ks, pre_med + 0.05 * dmed)
                # Second estimator (conservative): extrapolate the early
                # rise back to the local pre-onset level. The level
                # walk is late when the early rise is slow or hidden,
                # but a straight line overshoots on a curved (slowing)
                # rise, so use it only when the rise is roughly linear
                # and the crossing is at most 10 days before the walk.
                iw = next((j for j in range(m) if tc[j] >= onset), m - 1)
                if iw >= 5 and m - iw >= 8:
                    b_loc = med(yc[max(0, iw - 10):iw])
                    j_end = min(m, iw + 20)
                    s_e = lin(iw, j_end)[1]
                    # linearity: early-half vs late-half slope of the
                    # post-walk rise must agree within 50%
                    j_mid = iw + (j_end - iw) // 2
                    s1 = lin(iw, j_mid)[1]
                    s2 = lin(j_mid, j_end)[1]
                    if s_e > 0 and abs(s1 - s2) <= 0.5 * max(s1, s2):
                        cnt = j_end - iw
                        tbar = (Pt[j_end] - Pt[iw]) / cnt
                        ybar = (Py[j_end] - Py[iw]) / cnt
                        inter = ybar - s_e * tbar
                        t_cross = (b_loc - inter) / s_e
                        if onset - 10 <= t_cross < onset and t_cross >= tc[0]:
                            onset = t_cross
                change = ("sustained_rise", onset)
            else:
                onset = walk_back(tc, yc, ks, mid_level)
                change = ("step_stable", onset)

    # confirmation gates (tolerant: onset is estimated, true onset is
    # bracketed within a few days of it)
    if change is not None:
        lab, onset = change
        pre_n = sum(1 for x in ta if x < onset)
        post_n = sum(1 for x in ta if x >= onset)
        pre_span = (max([x for x in ta if x < onset], default=onset)
                    - min(ta)) if pre_n else 0.0
        post_span = (max(ta)
                     - min([x for x in ta if x >= onset], default=max(ta))
                     ) if post_n else 0.0
        if pre_n >= 5 and pre_span >= 8 and post_n >= 6 and post_span >= 10:
            return lab, onset
        # unconfirmed: keep as fallback, rule C may still apply
    else:
        change = None

    # ---- 6. rule C: departure only at the very end ------------------
    if rule_c(ta, ya, tc, yc, sig):
        return "insufficient_data", None

    if change is not None:
        return change
    return "no_change", None


def walk_back(tc, yc, ks, thr):
    """Onset = midpoint between the last pair of consecutive readings
    below thr and the first reading at/above it, walking back from the
    split index ks. The true onset is the midpoint of the two readings
    bracketing it (dev-1/4/6 all confirm this), and the midpoint is also
    the best guess when the change sits across a gap with no readings."""
    j = ks
    while j > 1:
        if yc[j - 1] < thr and yc[j - 2] < thr:
            return 0.5 * (tc[j - 1] + tc[j])
        j -= 1
    return tc[ks]


def find_spike(tc, yc, sig):
    m = len(yc)
    base = med(yc)
    thr = base + max(2 * sig, 0.09)
    # 3-reading rolling median, elevated where it clears thr
    up = []
    for i in range(m):
        lo = i - 1 if i > 0 else 0
        hi = i + 2 if i + 2 <= m else m
        up.append(med(yc[lo:hi]) > thr)
    # maximal elevated runs, merged across dips of at most 2 readings
    runs = []
    i = 0
    while i < m:
        if up[i]:
            a = i
            while i < m and up[i]:
                i += 1
            b = i - 1
            # absorb a short dip followed by another elevated run
            while True:
                j = b + 1
                while j < m and not up[j] and j - b <= 2:
                    j += 1
                if j < m and up[j] and j - b <= 3:
                    while j < m and up[j]:
                        j += 1
                    b = j - 1
                else:
                    break
            runs.append((a, b))
        else:
            i += 1
    best = None
    for a, b in runs:
        if b - a + 1 < 3:
            continue
        # a burst can pack many readings into <1.5 days; a run of >=6
        # readings is not a glitch even when its span is short
        if tc[b] - tc[a] < 1.5 and b - a + 1 < 6:
            continue
        pre = yc[:a]
        post = yc[b + 1:]
        if len(pre) < 5 or len(post) < 6:
            continue
        if tc[a] - tc[0] < 8 or tc[-1] - tc[b] < 10:
            continue
        pre_med = med(pre)
        post_med = med(post)
        mid_med = med(yc[a:b + 1])
        elev = mid_med - pre_med
        if elev < max(3 * sig, 0.12):
            continue
        if post_med - pre_med > min(0.5 * elev, max(4 * sig, 0.15)):
            continue
        score = elev
        if best is None or score > best[0]:
            best = (score, a)
    if best is None:
        return None
    return "spike_recovery", tc[best[1]]


def rule_c(ta, ya, tc, yc, sig):
    """True when the tail holds a clear upward departure of 2-5 elevated
    active readings whose window (last active time minus the midpoint
    between the last pre-departure active time and the first elevated
    tail time) is under 7 days."""
    n = len(yc)
    if n < 8:
        return False
    for k in range(5, 1, -1):
        tail = yc[n - k:]
        pre = yc[:n - k]
        if len(pre) < 6:
            continue
        pre_med = med(pre)
        if med(tail) - pre_med < max(4 * sig, 0.12):
            continue
        if sum(1 for x in tail if x > pre_med + max(3 * sig, 0.08)) < k - 1:
            continue
        # the departure must start at the tail: the readings just
        # before it sit at the baseline (a rise already climbing into
        # its tail is not a rule-C departure)
        if med(pre[-3:]) - pre_med > max(2 * sig, 0.05):
            continue
        # already decayed back (restart transient): last tail reading
        # sits at the baseline again
        if tail[-1] <= pre_med + max(3 * sig, 0.08):
            continue
        # return to an earlier high regime: an earlier half already
        # sits at the tail level
        half = len(pre) // 2
        tail_med = med(tail)
        if (med(pre[:half]) >= tail_med - max(3 * sig, 0.10)
                or med(pre[half:]) >= tail_med - max(3 * sig, 0.10)):
            continue
        # time window, on the full active timestamps (glitches kept)
        t_first_tail = tc[n - k]
        t_last_pre = max(x for x in ta if x < t_first_tail)
        if ta[-1] - 0.5 * (t_last_pre + t_first_tail) < 7:
            return True
    return False


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
