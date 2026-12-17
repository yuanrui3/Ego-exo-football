"""Release-only choice policies and separate, paired geometric replay grades."""
import numpy as np

from dataset import SPEC
from inference import ratio_ci

ARMS = ("hard", "full", "advanced")
GRADES = ("clear", "chain25", "chain35")


def choose(ix, risk, lane, progress, hard, full):
    """One choice per multi-option event, indexed in the original candidate rows.

    Singletons never enter the denominator. A fallback has multiple observed
    options but no challenger meeting all three safety constraints.
    """
    ix = np.asarray(ix)
    scores = [np.asarray(v, float) for v in (risk, lane, progress, hard, full)]
    if ix.ndim != 1 or any(v.shape != ix.shape or not np.isfinite(v).all() for v in scores):
        raise ValueError("Expected aligned, finite candidate vectors")
    risk, lane, progress, hard, full = scores
    edges = np.r_[0, np.flatnonzero(ix[1:] != ix[:-1]) + 1, len(ix)]
    if len(ix) and len(np.unique(ix[edges[:-1]])) != len(edges) - 1:
        raise ValueError("Candidates must be contiguous within events")

    out = {k: [] for k in ("first", *ARMS, "size")}
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi - lo < 2:
            continue
        first = lo + risk[lo:hi].argmin()
        cap = min(risk[first] + SPEC["risk_gap"], SPEC["risk_ceiling"])
        allowed = (risk[lo:hi] <= cap) & (lane[lo:hi] > 1.8)
        allowed[first - lo] = False
        # Reference has tie precedence. Keep the original order among challengers.
        rows = np.r_[first, lo + np.flatnonzero(allowed)]
        out["first"].append(first)
        out["size"].append(len(rows))
        for arm, score in zip(ARMS, (hard, full, progress)):
            out[arm].append(rows[score[rows].argmax()])
    return {k: np.asarray(v, dtype=np.intp) for k, v in out.items()}


def _compare(pairs):
    """Pairs contain all or just changed menus per game, with aligned grades."""
    n = sum(len(a) for a, _ in pairs)
    out = dict(n=n)
    for j, grade in enumerate(GRADES):
        graded, gains, losses = [], [], []
        reference = selected = 0
        for a, b in pairs:
            valid = np.isfinite(a[:, j]) & np.isfinite(b[:, j])
            old, new = a[valid, j], b[valid, j]
            graded.append(len(old))
            reference += int(old.sum())
            selected += int(new.sum())
            gains.append(int((new > old).sum()))
            losses.append(int((new < old).sum()))
        support = sum(graded)
        ci = ratio_ci([g - l for g, l in zip(gains, losses)], graded)
        out[grade] = dict(
            graded=support, missing=n - support, reference=reference, selected=selected,
            gained=sum(gains), lost=sum(losses),
            reference_rate=reference / support if support else None,
            selected_rate=selected / support if support else None,
            delta_pp=100 * (selected - reference) / support if support else None,
            ci95_pp=[None if v is None else 100 * v for v in ci])
    return out


def evaluate(list_of_pairs):
    """Compare decisions against the frozen minimum-risk lane, preserving games.

    Truth columns are geometric clear, clear with advanced outlet at 25 m,
    and the corresponding 35 m sensitivity. NaN denotes an unavailable grade.
    No grade is a factual completion label for an unplayed pass.
    """
    pairs = [(c, np.asarray(t, dtype=float)) for c, t in list_of_pairs]
    if not pairs:
        raise ValueError("At least one match is required")
    for _, t in pairs:
        if t.ndim != 2 or t.shape[1] != 3 or not ((t == 0) | (t == 1) | np.isnan(t)).all():
            raise ValueError("Expected three binary grades or NaN per candidate")
    sizes = np.concatenate([c["size"] for c, _ in pairs])
    n = len(sizes)
    fallback = int((sizes == 1).sum())
    out = dict(eligibility=dict(
        matches=len(pairs), menus=n, with_alternative=n - fallback, fallback=fallback,
        fallback_rate=fallback / n if n else None,
        mean_allowed=float(sizes.mean()) if n else None))
    for arm in ARMS:
        all_pairs, changes = [], []
        for c, t in pairs:
            old, new = t[c["first"]], t[c[arm]]
            changed = c["first"] != c[arm]
            all_pairs.append((old, new))
            changes.append((old[changed], new[changed]))
        counts = [len(a) for a, _ in changes]
        switch = _compare(changes)
        lower = switch["clear"]["ci95_pp"][0]
        checks = dict(
            minimum_switches=min(counts) >= SPEC["min_changes"],
            clearance=lower is not None and lower >= -SPEC["max_loss_pp"],
            **{k: switch[k]["gained"] > switch[k]["lost"] for k in GRADES[1:]})
        out[arm] = dict(
            all=_compare(all_pairs), switched=switch, switches_per_game=counts,
            switch_rate=switch["n"] / n if n else None, checks=checks,
            advance=all(checks.values()))
    return out
