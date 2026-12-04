#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads every *.in file in MAKEFUN_INPUT_DIR (default /input): a JSON object with
"timestamps" and "values". Writes the matching *.out file in
MAKEFUN_OUTPUT_DIR (default /output): {"label": ..., "onset_time": ...}.

Method, in brief: separate inactive floor readings from active ones by the
largest multiplicative gap in the lower half of the sorted values; drop
isolated glitches; apply the brief's insufficient-data rules A and B; then run
a robust change-point scan over a time-binned median series. The winning
change is classified by the shape after it (plateau -> step_stable, still
rising -> sustained_rise, returns to baseline -> spike_recovery); a separate
scan looks for a spike the step scan would only half-see. Rule C and the
confirmation requirements (counts and spans before/after onset) gate every
change label.

Entry point for the make.fun vibration trend classification competition:
reads MAKEFUN_INPUT_DIR, writes MAKEFUN_OUTPUT_DIR, no other side effects.
"""
import json, math, os, sys
from bisect import bisect_left

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])

def mad_sigma(xs, med):
    return 1.4826 * median([abs(x - med) for x in xs])

def split_floor(vals):
    """Return (active_mask,) — inactive floor readings sit in a tight low
    cluster separated by a clear multiplicative gap."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    sv = [vals[i] for i in order]
    hi = max(3, int(n * 0.6))
    cands = []
    for k in range(2, hi):
        if sv[k - 1] > 0 and sv[k] / sv[k - 1] >= 1.8:
            cands.append((sv[k] / sv[k - 1], k))
    cands.sort(reverse=True)
    active = [True] * n
    for _gap, k in cands:
        low = sv[:k]
        # the low cluster must be reasonably tight and leave a workable set
        if low[-1] <= 6.5 * low[0] and n - k >= 5:
            lowset = set(order[:k])
            active = [i not in lowset for i in range(n)]
            return active
    # fallback: 1-D k-means on log values; accept the low cluster as floor
    # only if a real step separates it from the rest.
    import math as _m
    lv = [_m.log(max(x, 1e-12)) for x in vals]
    c1, c2 = lv[max(0, n // 10)], lv[min(n - 1, int(n * 0.6))]
    assign = [0] * n
    for _ in range(60):
        changed = False
        for i in range(n):
            a = 0 if abs(lv[i] - c1) <= abs(lv[i] - c2) else 1
            if a != assign[i]:
                assign[i] = a; changed = True
        g1 = [lv[i] for i in range(n) if assign[i] == 0]
        g2 = [lv[i] for i in range(n) if assign[i] == 1]
        if not g1 or not g2:
            break
        c1, c2 = sum(g1) / len(g1), sum(g2) / len(g2)
        if not changed:
            break
    low_idx = [i for i in range(n) if assign[i] == 0]
    if 3 <= len(low_idx) <= 0.45 * n:
        low_vals = sorted(vals[i] for i in low_idx)
        high_min = min(vals[i] for i in range(n) if assign[i] == 1)
        p10 = low_vals[max(0, len(low_vals) // 10)]
        p90 = low_vals[min(len(low_vals) - 1, int(len(low_vals) * 0.9))]
        if high_min >= 1.35 * low_vals[-1] and p90 <= 2.5 * max(p10, 1e-12):
            lowset = set(low_idx)
            active = [i not in lowset for i in range(n)]
    return active

def mark_glitches(ts, vs):
    """Isolated single readings far from their active neighbours."""
    n = len(vs)
    glitch = [False] * n
    for i in range(n):
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        neigh = [vs[j] for j in range(lo, hi) if j != i]
        if len(neigh) < 2:
            continue
        med = median(neigh)
        if med <= 0:
            continue
        if vs[i] > 3.0 * med or vs[i] < med / 3.0:
            # isolated only if the neighbours agree with each other
            if max(neigh) <= 1.8 * min(neigh) or median(neigh) > 0 and max(neigh) / max(min(neigh), 1e-12) < 2.2:
                glitch[i] = True
    return glitch

def theil_sen_slope(ts, vs):
    n = len(vs)
    if n < 3:
        return 0.0
    slopes = []
    step = 1 if n <= 220 else max(1, n // 220)
    idx = list(range(0, n, step))
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            if ts[j] > ts[i]:
                slopes.append((vs[j] - vs[i]) / (ts[j] - ts[i]))
    return median(slopes) if slopes else 0.0

def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return {"label": "insufficient_data", "onset_time": None}
    active = split_floor(vs)
    a_idx = [i for i in range(n) if active[i]]
    if len(a_idx) < 5:  # floor split mis-fired; treat everything as active
        a_idx = list(range(n))
    ats = [ts[i] for i in a_idx]
    avs = [vs[i] for i in a_idx]
    glitch = mark_glitches(ats, avs)
    # Rule A: fewer than 15 active readings (glitches count, floor excluded)
    if len(a_idx) < 15:
        return {"label": "insufficient_data", "onset_time": None}
    # Rule B: active span under 14 days (glitch timestamps kept)
    if ats[-1] - ats[0] < 14:
        return {"label": "insufficient_data", "onset_time": None}
    # working series: active, de-glitched
    w_idx = [i for i in range(len(a_idx)) if not glitch[i]]
    wt = [ats[i] for i in w_idx]
    wv = [avs[i] for i in w_idx]
    if len(wt) < 12:
        return {"label": "insufficient_data", "onset_time": None}

    # --- bin the working series (<= 480 bins) for a fast robust scan ---
    span = wt[-1] - wt[0]
    nb = min(480, max(40, len(wt) // 6))
    bw = span / nb if span > 0 else 1.0
    bins = {}
    for t, v in zip(wt, wv):
        b = min(nb - 1, int((t - wt[0]) / bw)) if bw > 0 else 0
        bins.setdefault(b, []).append(v)
    bt, bv, bc = [], [], []
    for b in sorted(bins):
        bt.append(wt[0] + (b + 0.5) * bw)
        bv.append(median(bins[b]))
        bc.append(len(bins[b]))
    nb = len(bt)
    # prefix sums for O(1) segment means over bins (weighted by counts)
    pw = [0.0] * (nb + 1)
    pv = [0.0] * (nb + 1)
    for i in range(nb):
        pw[i + 1] = pw[i] + bc[i]
        pv[i + 1] = pv[i] + bc[i] * bv[i]
    def seg_mean(a, b):  # bins [a, b)
        w = pw[b] - pw[a]
        return (pv[b] - pv[a]) / w if w > 0 else 0.0

    pre_ref_n = max(6, int(len(wt) * 0.25))
    base_med = median(wv[:pre_ref_n])
    head = wv[:pre_ref_n]
    diffs = [abs(head[i + 1] - head[i]) for i in range(len(head) - 1)]
    sig_diff = 1.4826 * median(diffs) / math.sqrt(2) if diffs else mad_sigma(head, base_med)
    sigma = max(min(mad_sigma(head, base_med), sig_diff), 0.025 * max(base_med, 1e-9), 1e-9)

    # --- change-point scan over bin splits ---
    # a split is a candidate only if the confirmation counts/spans can hold:
    # >=6 working readings spanning >=10d before, >=7 spanning >=14d after.
    best = None  # (score, split_bin, pre_med, post_mean)
    for s in range(2, nb - 1):
        t_split = bt[s]
        i_pre = bisect_left(wt, t_split)
        pre_n = i_pre
        post_n = len(wt) - i_pre
        if pre_n < 6 or post_n < 7:
            continue
        if wt[i_pre - 1] - wt[0] < 10 or wt[-1] - wt[i_pre] < 14:
            continue
        pre_mean = seg_mean(0, s)
        post_mean = seg_mean(s, nb)
        shift = post_mean - pre_mean
        if shift <= 0:
            continue
        score = shift / sigma * math.sqrt(pre_n * post_n / (pre_n + post_n))
        if best is None or score > best[0]:
            best = (score, s, pre_mean, post_mean)
    # also: is there any significant upward departure at all? use the best split
    # regardless of confirmation spans, for rule C / spike handling.
    dep = None
    for s in range(2, nb - 1):
        pre_mean = seg_mean(0, s)
        post_mean = seg_mean(s, nb)
        shift = post_mean - pre_mean
        if shift <= 0:
            continue
        score = shift / sigma
        if dep is None or score > dep[0]:
            dep = (score, s, pre_mean, post_mean)

    def spike_scan():
        """Find an elevated segment that returns to baseline. Returns
        (onset_time, ) or None."""
        thresh_hi = base_med + max(4 * sigma, 0.30 * base_med)
        thresh_lo = base_med + max(2.5 * sigma, 0.18 * base_med)
        i = 0
        m = len(wt)
        while i < m:
            if wv[i] > thresh_hi:
                j = i
                while j + 1 < m and wv[j + 1] > thresh_lo:
                    j += 1
                seg_n = j - i + 1
                seg_span = wt[j] - wt[i]
                # recovery: enough readings after the segment, back near baseline
                after = wv[j + 1:]
                rec_ok = False
                if len(after) >= 4:
                    tail = after[-max(4, len(after) // 2):]
                    if abs(median(tail) - base_med) <= max(3 * sigma, 0.22 * base_med):
                        rec_ok = True
                # a restart transient decays from its first reading; a genuine
                # spike rises to a peak inside the segment
                peak_at = max(range(i, j + 1), key=lambda k: wv[k])
                transient = peak_at == i and seg_span < 2.0
                if rec_ok and seg_n >= 3 and seg_span >= 1.5 and not transient:
                    onset = wt[i] if i == 0 else 0.5 * (wt[i - 1] + wt[i])
                    return onset
                i = j + 1
            else:
                i += 1
        return None

    def walk_back_onset(split_time, pre_med, shift):
        """From the split, walk back while readings stay clearly departed
        (above pre + 0.35*shift); onset is the midpoint just before the first
        departed reading. For an abrupt step this stops at once; for a ramp it
        finds where the transition began."""
        i = bisect_left(wt, split_time)
        thresh = pre_med + 0.35 * shift
        j = i - 1
        while j >= 0 and wv[j] > thresh:
            j -= 1
        first_dep = j + 1
        if first_dep <= 0:
            return wt[0]
        return 0.5 * (wt[first_dep - 1] + wt[first_dep])

    # --- decide ---
    sp0 = spike_scan()
    if sp0 is not None:
        return {"label": "spike_recovery", "onset_time": sp0}
    confirmed = None
    if best is not None:
        score, s, pre_mean, post_mean = best
        if post_mean - pre_mean > max(2.6 * sigma, 0.13 * pre_mean):
            confirmed = (s, pre_mean, post_mean)
    if confirmed is not None:
        s, pre_mean, post_mean = confirmed
        # Rule C guard: if the whole departure is a short elevated tail of
        # 2-5 readings at the very end, it is not a confirmed change.
        i0g = bisect_left(wt, bt[s])
        pre_med_g = median(wv[:i0g]) if i0g > 0 else base_med
        thr_g = pre_med_g + 0.5 * (post_mean - pre_med_g)
        elev = [i for i in range(len(wt)) if wv[i] > thr_g]
        if elev:
            start = elev[-1]
            while start - 1 >= 0 and (start - 1) in set(elev[-6:]) or (start - 1 >= 0 and wv[start - 1] > thr_g):
                start -= 1
            tail = [i for i in elev if i >= start]
            if len(tail) <= 5 and elev[-1] == len(wt) - 1:
                mid = 0.5 * (wt[start - 1] + wt[start]) if start > 0 else wt[0]
                if wt[-1] - mid < 7:
                    return {"label": "insufficient_data", "onset_time": None}
        t_split = bt[s]
        i0 = bisect_left(wt, t_split)
        post_t, post_v = wt[i0:], wv[i0:]
        tail_n = max(5, len(post_v) // 4)
        tail_med = median(post_v[-tail_n:])
        onset = 0.5 * (wt[i0 - 1] + wt[i0]) if i0 > 0 else wt[0]
        # returns to baseline -> the "step" was the front of a spike
        if abs(tail_med - pre_mean) <= max(3 * sigma, 0.22 * pre_mean) and post_mean > pre_mean + max(3 * sigma, 0.2 * pre_mean):
            sp = spike_scan()
            return {"label": "spike_recovery", "onset_time": sp if sp is not None else onset}
        # still rising through the end?
        third = max(2, len(post_v) // 3)
        first_med = median(post_v[:third])
        last_med = median(post_v[-third:])
        slope = theil_sen_slope(post_t, post_v)
        rise_span_days = post_t[-1] - post_t[0]
        if (last_med - first_med > max(3 * sigma, 0.15 * pre_mean)
                and slope > 0 and slope * rise_span_days > max(3 * sigma, 0.15 * pre_mean)):
            tail_level = median(wv[-max(5, len(wv) // 5):])
            lo_thr = base_med + max(3 * sigma, 0.05 * (tail_level - base_med))
            hi_thr = base_med + max(2 * sigma, 0.03 * (tail_level - base_med))
            rise_onset = onset
            for i in range(len(wt)):
                if wv[i] > lo_thr and all(x > hi_thr for x in wv[i:i + 5]):
                    rise_onset = 0.5 * (wt[i - 1] + wt[i]) if i > 0 else wt[0]
                    break
            return {"label": "sustained_rise", "onset_time": rise_onset}
        return {"label": "step_stable", "onset_time": onset}

    # no confirmable step/rise: maybe a spike
    sp = spike_scan()
    if sp is not None:
        return {"label": "spike_recovery", "onset_time": sp}
    # an unconfirmable departure at the very end -> rule C territory
    if dep is not None:
        score, s, pre_mean, post_mean = dep
        if post_mean - pre_mean > max(3.5 * sigma, 0.18 * pre_mean):
            t_split = bt[s]
            i0 = bisect_left(wt, t_split)
            post_n = len(wt) - i0
            if i0 > 0 and wt[-1] - wt[i0] < 14:
                mid = 0.5 * (wt[i0 - 1] + wt[i0])
                if post_n <= 6 or (wt[-1] - mid) < 7 or post_n <= 12:
                    return {"label": "insufficient_data", "onset_time": None}
    return {"label": "no_change", "onset_time": None}

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            data = json.load(f)
        ts = [float(x) for x in data["timestamps"]]
        vs = [float(x) for x in data["values"]]
        ans = classify(ts, vs)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            f.write(json.dumps(ans) + "\n")

if __name__ == "__main__":
    main()
