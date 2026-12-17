"""One vote per decision. Resample and flip signs only at match level."""
from collections import Counter
from itertools import combinations_with_replacement, product
from math import factorial, prod


def pct(n, d):
    return 100 * n / d if d else None


def summarize(flags):
    rows = [r for r in flags if r["grade"] is not None]
    g = [r["grade"] for r in rows]
    n = len(g)
    both = [v for v in g if v["clear_a"] and v["clear_b"]]
    out = dict(flags=len(flags), n=n, missing=len(flags) - n, both_clear=len(both),
               both_clear_pct=pct(len(both), n))
    for side in ("a", "b"):
        clear = [v for v in g if v["clear_" + side]]
        out["clear_" + side] = len(clear)
        out["clear_pct_" + side] = pct(len(clear), n)
        out["chain_" + side] = sum(v["outlet_" + side] for v in clear)
        out["chain_pct_" + side] = pct(out["chain_" + side], n)
        out["external_chain_" + side] = sum(v["external_" + side] for v in clear)
        out["outlet_" + side] = sum(v["outlet_" + side] for v in g)
        out["only_" + side + "_clear"] = len(clear) - len(both)
    for metric in ("clear", "chain", "external_chain", "outlet"):
        out[metric + "_gap_pp"] = pct(out[metric + "_a"] - out[metric + "_b"], n)
    out["neither_clear"] = n - out["clear_a"] - out["clear_b"] + len(both)
    for key in ("outlet", "external"):
        a, b = key + "_a", key + "_b"
        wins = sum(v[a] and not v[b] for v in both)
        losses = sum(v[b] and not v[a] for v in both)
        shared = sum(v[a] and v[b] for v in both)
        out["both_clear_" + key] = dict(a_only=wins, b_only=losses, both=shared,
                                        neither=len(both) - shared - wins - losses,
                                        gap_pp=pct(wins - losses, len(both)))
    out["confirmed_pct_all_flags"] = pct(out["both_clear_outlet"]["a_only"], len(flags))
    out["confirmed_same_target"] = sum(v["matched_a"] and not v["outlet_b"] for v in both)
    out["confirmed_same_external_target"] = sum(v["matched_external_a"] and not v["outlet_b"] for v in both)
    out["matched_forward_target"] = sum(v["matched_a"] for v in g)
    out["matched_external_target"] = sum(v["matched_external_a"] for v in g)
    out["first"] = dict(Counter(r["first"] for r in rows))
    if n:
        out["a_farther_forward"] = sum(v["depth_gap_m"] > 0 for v in g)
        for field in ("depth_gap_m", "space_gap_m"):
            out["mean_" + field] = sum(v[field] for v in g) / n
        out["mean_abs_risk_gap_pp"] = sum(abs(r["risk_a"] - r["risk_b"]) for r in rows) * 100 / n
        out["mean_risk_gap_pp"] = sum(r["risk_a"] - r["risk_b"] for r in rows) * 100 / n
    return out


def interval(hist, tail_percent):
    # Inverse empirical CDF with multiplicities for ordered draws.
    total = sum(hist.values())
    if not total:
        return None
    def quantile(q):
        count = 0
        for value, weight in sorted(hist.items()):
            count += weight
            if count * 100 >= total * q:
                return value
    return [quantile(tail_percent), quantile(100 - tail_percent)]


def uncertainty(matches):
    k = len(matches)
    counts = [m["n"] for m in matches]
    safety = [m["clear_a"] - m["clear_b"] for m in matches]
    attack = [m["chain_a"] - m["chain_b"] for m in matches]
    safety_dist, attack_dist = Counter(), Counter()
    for draw in combinations_with_replacement(range(k), k):
        n = sum(counts[i] for i in draw)
        if not n:
            continue
        weight = factorial(k) // prod(factorial(t) for t in Counter(draw).values())
        safety_dist[pct(sum(safety[i] for i in draw), n)] += weight
        attack_dist[pct(sum(attack[i] for i in draw), n)] += weight
    flips = [abs(sum(s * d for s, d in zip(signs, attack, strict=True)))
             for signs in product((-1, 1), repeat=k)]
    extreme = sum(value >= abs(sum(attack)) for value in flips)
    return dict(ordered_draws=k ** k, usable_draws=sum(safety_dist.values()),
                clear_90_pp=interval(safety_dist, 5), chain_95_pp=interval(attack_dist, 2.5),
                sign_flips=len(flips), extreme_flips=extreme,
                two_sided_p=extreme / len(flips) if sum(counts) else None)


def summarize_group(games, cutoff, rule):
    flags = [r for _, rows in games.values() for r in rows]
    flow = sum((counts for counts, _ in games.values()), Counter())
    per_game = {mid: dict(flow=counts, pairs=summarize(rows)) for mid, (counts, rows) in games.items()}
    matches = [g["pairs"] for g in per_game.values()]
    u = uncertainty(matches)
    p = summarize(flags)
    if p["n"]:
        bound = rule["max_abs_gap_pp"]
        checks = dict(
            sample=all(m["n"] >= rule["min_per_game"] for m in matches),
            clear_each=min(p["clear_a"], p["clear_b"]) >= rule["min_clear"] * p["n"],
            both_clear=p["both_clear"] >= rule["min_both"] * p["n"],
            safety_point=abs(p["clear_gap_pp"]) <= bound,
            safety_interval=max(map(abs, u["clear_90_pp"])) <= bound,
            practical_lift=p["chain_gap_pp"] >= rule["min_attack_lift_pp"],
            both_clear_advantage=p["both_clear_outlet"]["a_only"] > p["both_clear_outlet"]["b_only"],
            match_test=u["two_sided_p"] <= rule["max_p"])
    else:
        checks = dict(sample=False)
    return dict(flow=flow, coverage_pct=pct(len(flags), flow["eligible"]),
                pooled=p, by_game=per_game, uncertainty=u, checks=checks, meets_criteria=all(checks.values()),
                issued=summarize([r for r in flags if r["issued"]]),
                withheld=summarize([r for r in flags if not r["issued"]]),
                within_margin=summarize([r for r in flags if r["projected_gap_m"] <= cutoff]))
