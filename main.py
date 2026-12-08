"""Exact 0/1 knapsack solver (program/v1, Python 3.13, stdlib only).

Reads one batch from /input/<id>.in, writes one answer per case to
/output/<id>.out.  Every answer is the exact optimal total value.

Method choice per case (all exact, no heuristics):
  * drop items heavier than W and items of value 0;
  * if every usable item fits, the answer is their total value;
  * otherwise pick the cheapest exact method for the case:
      - DP over capacities when n * W <= 2,000,000,
      - DP over values when n * total_value <= 2,000,000,
      - meet-in-the-middle when n <= 34,
      - Pareto-frontier DP as a safety net.
  Weight DP and value DP use a single list-comprehension inner loop
  per item (zip of the shifted slice against the array itself),
  which runs at comprehension speed instead of a Python-level loop.
"""

import os
import sys
from bisect import bisect_right

INF = 1 << 62
LIM = 2000000


def dp_weight(items, W):
    """Max value with capacity W. items: list of (weight, value)."""
    dp = [0] * (W + 1)
    for w, v in items:
        # dp[c] = max(dp[c], dp[c - w] + v) for c >= w; the slice
        # assignment evaluates the whole comprehension first, so
        # reading dp (unshifted) beside its own copy is safe.
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def dp_value(items, W, total_v):
    """Max value with capacity W via min-weight-for-value DP."""
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        # dp[x] = min(dp[x], dp[x - v] + w) for x >= v
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    return max([i for i, d in enumerate(dp) if d <= W], default=0)


def _subsets(half, W):
    """All (weight, value) pairs of subsets of half with weight <= W."""
    subs = [(0, 0)]
    for w, v in half:
        subs = subs + [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
    return subs


def mitm(items, W):
    """Meet in the middle for n <= 34."""
    n = len(items)
    h = n // 2
    left = _subsets(items[:h], W)
    right = _subsets(items[h:], W)
    right.sort()
    # Pareto-prune right: increasing weight, strictly increasing value.
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    for w1, v1 in left:
        rem = W - w1
        if rem < 0:
            continue
        i = bisect_right(rw, rem) - 1
        if i >= 0:
            tot = v1 + rv[i]
            if tot > ans:
                ans = tot
    return ans


def pareto(items, W):
    """Exact sparse frontier DP (fallback; exact for every case)."""
    front = [(0, 0)]  # (weight, value), weight asc, value strictly asc
    for w, v in items:
        cand = []
        for fw, fv in front:
            nw = fw + w
            if nw <= W:
                cand.append((nw, fv + v))
        if not cand:
            continue
        merged = sorted(front + cand)
        new = []
        best = -1
        for mw, mv in merged:
            if mv > best:
                best = mv
                new.append((mw, mv))
        front = new
    return front[-1][1]


def group_by_weight(items, W):
    """Keep, per weight w, only the top W//w values.

    Safe: any feasible set holds at most W//w items of weight w,
    and among those the highest-value ones are always at least as
    good.  This collapses the many-small-items cases.
    """
    items.sort(key=lambda t: (t[0], -t[1]))
    kept = []
    i = 0
    n = len(items)
    while i < n:
        w = items[i][0]
        j = i
        k = W // w
        while j < n and items[j][0] == w and j - i < k:
            kept.append(items[j])
            j += 1
        while j < n and items[j][0] == w:
            j += 1
        i = j
    return kept


def solve_case(items, W, total_v):
    """items: usable (weight <= W, value > 0), not all fitting."""
    n = len(items)
    if n == 1:
        return items[0][1]
    # Collapse many items sharing a small weight.
    if n > 100:
        items = group_by_weight(items, W)
        n = len(items)
        if n == 1:
            return items[0][1]
        total_v = 0
        for _, v in items:
            total_v += v
    cost_w = n * W if W <= LIM else None
    cost_v = n * total_v if total_v <= LIM else None
    cost_m = None
    if n <= 34:
        cost_m = ((1 << (n // 2)) + (1 << (n - n // 2))) * 8
    best = None
    which = 3  # pareto fallback: exact, used only if no bound applies
    if cost_w is not None and cost_w <= LIM:
        best = cost_w
        which = 0
    if cost_v is not None and cost_v <= LIM:
        if best is None or cost_v + total_v < best:
            best = cost_v + total_v
            which = 1
    if cost_m is not None:
        if best is None or cost_m < best:
            best = cost_m
            which = 2
    if which == 0:
        return dp_weight(items, W)
    if which == 1:
        return dp_value(items, W, total_v)
    if which == 2:
        return mitm(items, W)
    return pareto(items, W)


def main():
    if len(sys.argv) > 1:
        inpath = sys.argv[1]
        outpath = sys.argv[2] if len(sys.argv) > 2 else None
    else:
        # The harness mounts the case's input at /input and the output
        # at /output in a container, and hands the same directories to
        # the entry through MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR on
        # the process driver (in a container those hold /input and
        # /output themselves), so read the variables first.
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        names = os.listdir(in_dir)
        inpath = os.path.join(in_dir, names[0])
        stem = os.path.splitext(names[0])[0]
        outpath = os.path.join(out_dir, stem + ".out")
    with open(inpath, "rb") as f:
        data = f.read().split()
    nums = list(map(int, data))
    idx = 0
    t = nums[0]
    idx = 1
    out = []
    ap = out.append
    for _ in range(t):
        n_in = nums[idx]
        W = nums[idx + 1]
        idx += 2
        if W == 0 or n_in == 0:
            idx += 2 * n_in
            ap("0")
            continue
        items = []
        tot_w = 0
        tot_v = 0
        for _ in range(n_in):
            w = nums[idx]
            v = nums[idx + 1]
            idx += 2
            if w <= W and v > 0:
                items.append((w, v))
                tot_w += w
                tot_v += v
        if not items:
            ap("0")
        elif tot_w <= W:
            ap(str(tot_v))
        else:
            ap(str(solve_case(items, W, tot_v)))
    if outpath is None:
        sys.stdout.write("\n".join(out) + "\n")
    else:
        d = os.path.dirname(outpath)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(outpath, "w") as f:
            f.write("\n".join(out))
            f.write("\n")


if __name__ == "__main__":
    main()
