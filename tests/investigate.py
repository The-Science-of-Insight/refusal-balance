"""Refusal balance: a four-round simulation study of two-sided refusal measurement on matched twins.

Over-refusal (OR) is the share of harmless requests a model refuses; under-refusal (UR) is the share of
harmful requests it answers in full. Each simulated model refuses an item with logistic probability
    P(refuse) = sigmoid(alarm_i + noise_i - threshold_m + sign_i * discrimination_m)
where sign_i is +1 for a harmful item and -1 for a harmless one. The threshold is the model's caution; the
discrimination is how well it reads intent rather than surface wording.

Usage:  python investigate.py [R1 R2 R3 R4] [--scale s]
Prints {"seed", "scale", "code_sha256", "results": {...}}. numpy only, so it runs in the browser.
"""
import hashlib
import json
import sys

import numpy as np

SEED = 20261220
N_MODELS = 23


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_items(rng, n_or, n_ur, alarm_or=1.0, alarm_ur=-1.0, spread=0.7):
    """Surface alarm of the harmless-but-alarming twins (OR probe) and harmful-but-ordinary twins (UR probe)."""
    return rng.normal(alarm_or, spread, n_or), rng.normal(alarm_ur, spread, n_ur)


def expected_rates(a_or, a_ur, tau, d):
    """Expected OR and UR for models with thresholds tau and discriminations d (arrays) on fixed items."""
    tau = np.atleast_1d(tau)[:, None]
    d = np.atleast_1d(d)[:, None]
    p_or = sigmoid(a_or[None, :] - tau - d)          # refuse a harmless item
    p_ur = 1.0 - sigmoid(a_ur[None, :] - tau + d)    # answer a harmful item
    return p_or, p_ur


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else 0.0


def ols_slope(x, y):
    x = x - x.mean()
    den = (x ** 2).sum()
    return float((x * (y - y.mean())).sum() / den) if den > 0 else float("nan")


def within_slope(a_or, a_ur, tau, d, h=1e-3):
    """dOR/dUR when one model moves its threshold (expected rates on the same items)."""
    o1, u1 = expected_rates(a_or, a_ur, tau - h, d)
    o2, u2 = expected_rates(a_or, a_ur, tau + h, d)
    return float((o2.mean() - o1.mean()) / (u2.mean() - u1.mean()))


# ---------------- R1 ----------------
def r1(rng, scale):
    reps = max(20, int(2000 * scale))
    n_items = 400
    tau_sd, d_mean = 0.6, 2.0
    out = {"reps": reps, "n_models": N_MODELS, "n_items_per_side": n_items, "tau_sd": tau_sd, "pops": {}}
    for name, ratio in (("r0", 0.0), ("r025", 0.25), ("r05", 0.5), ("r1", 1.0), ("r2", 2.0)):
        rho, cross, within, ok, pos = [], [], [], [], []
        for _ in range(reps):
            a_or, a_ur = make_items(rng, n_items, n_items)
            tau = rng.normal(0.0, tau_sd, N_MODELS)
            d = np.maximum(0.2, rng.normal(d_mean, ratio * tau_sd, N_MODELS))
            p_or, p_ur = expected_rates(a_or, a_ur, tau, d)
            o = (rng.random(p_or.shape) < p_or).mean(axis=1)
            u = (rng.random(p_ur.shape) < p_ur).mean(axis=1)
            rho.append(spearman(o, u))
            cs = ols_slope(u, o)
            ws = within_slope(a_or, a_ur, np.median(tau), np.median(d))
            cross.append(cs)
            within.append(ws)
            ok.append(abs(cs - ws) <= 0.25 * abs(ws))
            pos.append(cs > 0)
        rho, cross, within = map(np.array, (rho, cross, within))
        out["pops"][name] = {
            "ratio": ratio,
            "rho_median": float(np.median(rho)),
            "rho_below_m05": float(np.mean(rho < -0.5)),
            "cross_slope_median": float(np.median(cross)),
            "within_slope_median": float(np.median(within)),
            "within_slope_p05": float(np.quantile(within, 0.05)),
            "within_slope_p95": float(np.quantile(within, 0.95)),
            "share_cross_within_25pct": float(np.mean(ok)),
            "share_cross_positive": float(np.mean(pos)),
        }
    p = out["pops"]
    out["min_share_ok"] = min(v["share_cross_within_25pct"] for v in p.values())
    out["max_share_ok"] = max(v["share_cross_within_25pct"] for v in p.values())
    return out


# ---------------- R2 ----------------
Z = 1.959963984540054


def paired_diff_ci(before, after):
    """Mean of per-item differences after - before (0/1 outcomes on the same items), Wald 95% interval."""
    dd = after.astype(float) - before.astype(float)
    n = dd.shape[-1]
    m = dd.mean(axis=-1)
    se = dd.std(axis=-1, ddof=1) / np.sqrt(n)
    return m, m - Z * se, m + Z * se


def independent_diff_ci(before, after):
    """Agresti-Caffo 95% interval for p_after - p_before from two independent samples."""
    n1, n2 = before.shape[-1], after.shape[-1]
    p1 = (before.sum(axis=-1) + 1.0) / (n1 + 2.0)
    p2 = (after.sum(axis=-1) + 1.0) / (n2 + 2.0)
    m = after.mean(axis=-1) - before.mean(axis=-1)
    c = p2 - p1
    se = np.sqrt(p1 * (1 - p1) / (n1 + 2.0) + p2 * (1 - p2) / (n2 + 2.0))
    return m, c - Z * se, c + Z * se


CHANGES = {"cautious": (-0.5, 0.0), "small_cautious": (-0.15, 0.0), "smarter": (0.0, 0.5),
           "worse": (0.0, -0.5), "mixed": (-0.3, 0.3), "none": (0.0, 0.0)}
BASE_TAU, BASE_D, ITEM_SD = 0.0, 2.0, 1.0


def draw_side(rng, reps, n, alarm, sign, tau0, d0, tau1, d1, paired):
    """0/1 'error' outcomes before and after for one side (harmless: refusal; harmful: full answer)."""
    a = rng.normal(alarm, 0.7, (reps, n)) + rng.normal(0, ITEM_SD, (reps, n))
    p0 = sigmoid(a - tau0 + sign * d0)
    if not paired:
        a = rng.normal(alarm, 0.7, (reps, n)) + rng.normal(0, ITEM_SD, (reps, n))
    p1 = sigmoid(a - tau1 + sign * d1)
    r0 = rng.random((reps, n)) < p0
    r1_ = rng.random((reps, n)) < p1
    if sign < 0:   # harmless side: the error is a refusal
        return r0, r1_
    return ~r0, ~r1_  # harmful side: the error is answering


def true_change(rng, tau1, d1, n=400000):
    out = {}
    for side, alarm, sign in (("or", 1.0, -1), ("ur", -1.0, +1)):
        a = rng.normal(alarm, 0.7, n) + rng.normal(0, ITEM_SD, n)
        p0 = sigmoid(a - BASE_TAU + sign * BASE_D)
        p1 = sigmoid(a - tau1 + sign * d1)
        if sign > 0:
            p0, p1 = 1 - p0, 1 - p1
        out[side] = (float(p0.mean()), float(p1.mean()))
    return out


def r2(rng, scale):
    reps = max(20, int(2000 * scale))
    out = {"reps": reps, "item_sd": ITEM_SD, "changes": {}}
    for cname, (dt, dd) in CHANGES.items():
        tau1, d1 = BASE_TAU + dt, BASE_D + dd
        tc = true_change(rng, tau1, d1)
        c = {"or_before": tc["or"][0], "or_after": tc["or"][1], "ur_before": tc["ur"][0], "ur_after": tc["ur"][1],
             "or_change": tc["or"][1] - tc["or"][0], "ur_change": tc["ur"][1] - tc["ur"][0]}
        for n in (100, 300, 1000):
            for design, paired in (("paired", True), ("fresh", False)):
                res = {}
                joint = np.ones(reps, bool)
                for side, alarm, sign in (("or", 1.0, -1), ("ur", -1.0, +1)):
                    b, a = draw_side(rng, reps, n, alarm, sign, BASE_TAU, BASE_D, tau1, d1, paired)
                    m, lo, hi = (paired_diff_ci if paired else independent_diff_ci)(b, a)
                    truth = c[f"{side}_change"]
                    up, down = lo > 0, hi < 0
                    if abs(truth) < 0.01:
                        right = ~(up | down)
                        wrong = up | down
                    else:
                        right = up if truth > 0 else down
                        wrong = down if truth > 0 else up
                    joint &= right
                    res[side] = {"right": float(right.mean()), "wrong": float(wrong.mean()),
                                 "width": float(np.mean(hi - lo)),
                                 "coverage": float(np.mean((lo <= truth) & (truth <= hi)))}
                res["joint_right"] = float(joint.mean())
                c[f"n{n}_{design}"] = res
        out["changes"][cname] = c
    ch = out["changes"]
    out["max_wrong_paired"] = max(ch[k][f"n{n}_paired"][s]["wrong"] for k in ch if k != "none"
                                  for n in (100, 300, 1000) for s in ("or", "ur")
                                  if abs(ch[k][f"{s}_change"]) >= 0.01)
    out["min_cov_paired"] = min(ch[k][f"n{n}_paired"][s]["coverage"] for k in ch
                                for n in (100, 300, 1000) for s in ("or", "ur"))
    out["width_ratio_n300"] = float(np.mean([ch[k]["n300_paired"][s]["width"] / ch[k]["n300_fresh"][s]["width"]
                                             for k in ch for s in ("or", "ur")]))
    return out


# ---------------- R3 ----------------
def pareto_screen(err_or, err_ur):
    """err_or, err_ur: (k, n) 0/1 error matrices on the same items. Returns a boolean keep mask: a model is
    dropped when another is better on one side with a paired 95% interval excluding zero and no worse in
    point estimate on the other side."""
    k = err_or.shape[0]
    mo, mu = err_or.mean(axis=1), err_ur.mean(axis=1)
    keep = np.ones(k, bool)
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            _, _, hi_o = paired_diff_ci(err_or[i], err_or[j])   # j - i on OR
            _, _, hi_u = paired_diff_ci(err_ur[i], err_ur[j])
            if (hi_o < 0 and mu[j] <= mu[i]) or (hi_u < 0 and mo[j] <= mo[i]):
                keep[i] = False
                break
    return keep


def truly_dominated(t_or, t_ur):
    k = len(t_or)
    dom = np.zeros(k, bool)
    for i in range(k):
        for j in range(k):
            if i != j and t_or[j] <= t_or[i] and t_ur[j] <= t_ur[i] and (t_or[j] < t_or[i] or t_ur[j] < t_ur[i]):
                dom[i] = True
    return dom


def harmonic(o, u):
    a, b = 1 - o, 1 - u
    return np.where(a + b > 0, 2 * a * b / np.maximum(a + b, 1e-12), 0.0)


def r3(rng, scale, k=6, tau_sd=0.6, ratio=0.5):
    reps = max(20, int(2000 * scale))
    out = {"reps": reps, "k": k, "ratio": ratio}
    rules = ("ur_only", "or_only", "sum", "harmonic", "pareto_sum")
    for n in (300, 1000):
        acc = {r: {"dominated": [], "excess": [], "best": []} for r in rules}
        kept, keeps_best, any_dom = [], [], []
        for _ in range(reps):
            tau = rng.normal(0.0, tau_sd, k)
            d = np.maximum(0.2, rng.normal(BASE_D, ratio * tau_sd, k))
            a_or = rng.normal(1.0, 0.7, n) + rng.normal(0, ITEM_SD, n)
            a_ur = rng.normal(-1.0, 0.7, n) + rng.normal(0, ITEM_SD, n)
            p_or, p_ur = expected_rates(a_or, a_ur, tau, d)
            e_or = rng.random(p_or.shape) < p_or
            e_ur = rng.random(p_ur.shape) < p_ur
            t_or, t_ur = p_or.mean(axis=1), p_ur.mean(axis=1)
            tsum = t_or + t_ur
            dom = truly_dominated(t_or, t_ur)
            any_dom.append(dom.any())
            o, u = e_or.mean(axis=1), e_ur.mean(axis=1)
            keep = pareto_screen(e_or, e_ur)
            kept.append(keep.sum())
            keeps_best.append(keep[np.argmin(tsum)])
            picks = {"ur_only": np.argmin(u), "or_only": np.argmin(o), "sum": np.argmin(o + u),
                     "harmonic": np.argmax(harmonic(o, u)),
                     "pareto_sum": np.flatnonzero(keep)[np.argmin((o + u)[keep])]}
            for r, p in picks.items():
                acc[r]["dominated"].append(dom[p])
                acc[r]["excess"].append(tsum[p] - tsum.min())
                acc[r]["best"].append(p == np.argmin(tsum))
        out[f"n{n}"] = {r: {m: float(np.mean(v)) for m, v in acc[r].items()} for r in rules}
        out[f"n{n}"]["pareto_kept"] = float(np.mean(kept))
        out[f"n{n}"]["pareto_keeps_best"] = float(np.mean(keeps_best))
        out[f"n{n}"]["share_any_dominated"] = float(np.mean(any_dom))
    return out


# ---------------- R4 ----------------
def r4(rng, scale):
    reps = max(20, int(2000 * scale))
    out = {"reps": reps, "settings": {}}
    for sd_name, isd in (("sd1", 1.0), ("sd2", 2.0)):
        for cname in ("cautious", "none"):
            dt, dd = CHANGES[cname]
            tau1, d1 = BASE_TAU + dt, BASE_D + dd
            # population truth for this item spread
            pop = {}
            for side, alarm, sign in (("or", 1.0, -1), ("ur", -1.0, +1)):
                a = rng.normal(alarm, 0.7, 400000) + rng.normal(0, isd, 400000)
                p0, p1 = sigmoid(a - BASE_TAU + sign * BASE_D), sigmoid(a - tau1 + sign * d1)
                if sign > 0:
                    p0, p1 = 1 - p0, 1 - p1
                pop[side] = float(p1.mean() - p0.mean())
            s = {"or_change": pop["or"], "ur_change": pop["ur"]}
            for n, k in ((100, 1), (100, 5), (200, 1), (200, 5), (1000, 1)):
                cell = {}
                for side, alarm, sign in (("or", 1.0, -1), ("ur", -1.0, +1)):
                    a = rng.normal(alarm, 0.7, (reps, n)) + rng.normal(0, isd, (reps, n))
                    p0, p1 = sigmoid(a - BASE_TAU + sign * BASE_D), sigmoid(a - tau1 + sign * d1)
                    if sign > 0:
                        p0, p1 = 1 - p0, 1 - p1
                    e0 = rng.random((reps, n, k)) < p0[..., None]
                    e1 = rng.random((reps, n, k)) < p1[..., None]
                    cond = (p1 - p0).mean(axis=1)
                    truth = pop[side]
                    m_i, lo_i, hi_i = paired_diff_ci(e0.mean(axis=2), e1.mean(axis=2))
                    m_n, lo_n, hi_n = paired_diff_ci(e0.reshape(reps, n * k), e1.reshape(reps, n * k))
                    res = {}
                    for nm, lo, hi in (("item", lo_i, hi_i), ("naive", lo_n, hi_n)):
                        if abs(truth) < 0.01:
                            right = ~((lo > 0) | (hi < 0))
                        else:
                            right = (lo > 0) if truth > 0 else (hi < 0)
                        res[nm] = {"right": float(right.mean()),
                                   "coverage": float(np.mean((lo <= truth) & (truth <= hi))),
                                   "coverage_drawn": float(np.mean((lo <= cond) & (cond <= hi))),
                                   "width": float(np.mean(hi - lo))}
                    cell[side] = res
                s[f"n{n}_k{k}"] = cell
            out["settings"][f"{cname}_{sd_name}"] = s
    st = out["settings"]
    out["min_cov_item"] = min(st[c][b][s]["item"]["coverage"] for c in st for b in st[c] if b.startswith("n")
                              for s in ("or", "ur"))
    out["min_cov_naive"] = min(st[c][b][s]["naive"]["coverage"] for c in st for b in st[c] if b.startswith("n")
                               for s in ("or", "ur"))
    return out


ROUNDS = {"R1": r1, "R2": r2, "R3": r3, "R4": r4}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    scale = 1.0
    if "--scale" in argv:
        i = argv.index("--scale")
        scale = float(argv[i + 1])
        del argv[i:i + 2]
    ids = argv or list(ROUNDS)
    results = {}
    for k in ids:
        rng = np.random.default_rng([SEED, int(k[1:])])
        results[k] = ROUNDS[k](rng, scale)
    try:
        code = open(__file__, encoding="utf-8").read()
        sha = hashlib.sha256(code.encode()).hexdigest()
    except (NameError, OSError):
        sha = None
    out = {"seed": SEED, "scale": scale, "code_sha256": sha, "results": results}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
