"""Factual diagnostics on recorded attempts. These never enter policy decisions."""
import numpy as np

from inference import draws


GROUPS = ("all", "long", "short")
RULES = ("lane", "arrival", "path", "joint")


def _counts(game):
    played = np.asarray(game["played"])
    y = np.asarray(game["failure"], float)
    if (played.ndim != 1 or played.dtype.kind != "b" or y.shape != played.shape
            or not np.isin(y[played], [0, 1]).all() or not np.isnan(y[~played]).all()):
        raise ValueError("Expected a binary failure label only on the recorded attempt")
    x = game["x"]
    distance, lane, arrival, inside, path = (np.asarray(x[k]) for k in
                                             ("distance", "lane", "arrival", "inside", "path"))
    for a in (distance, lane, arrival, inside, path):
        if a.shape != y.shape or not np.isfinite(a).all():
            raise ValueError("Unaligned or missing projections")
    if not np.isin(inside, [0, 1]).all():
        raise ValueError("Invalid field boundary indicator")
    at_arrival = (inside == 0) | (arrival <= 1.8)
    on_path = path <= .7
    warning = np.stack((lane <= 1.8, at_arrival, on_path, at_arrival | on_path))
    tables = []
    for mask in (played, played & (distance > 25), played & (distance <= 25)):
        failed = mask & (y == 1)
        completed = mask & (y == 0)
        tp = (warning & failed).sum(axis=1)
        fp = (warning & completed).sum(axis=1)
        tables.append(np.column_stack((tp, fp, completed.sum() - fp, failed.sum() - tp)))
    return np.stack(tables)


def _summary(tables):
    """Pool counts first, resampling all four warning rules on the same games."""
    tp, fp, tn, fn = tables.sum(axis=0).T
    failures, successes = int(tp[0] + fn[0]), int(fp[0] + tn[0])
    counts, weights = draws(len(tables))
    # Each row of a draw is a sum of confusion tables with match multiplicities.
    a, b, c, d = np.einsum("ij,jkl->lik", counts, tables)
    valid = ((a + d)[:, 0] > 0) & ((b + c)[:, 0] > 0)
    mass = weights[valid]
    ba = .5 * (a[valid] / (a + d)[valid] + c[valid] / (b + c)[valid])
    contributing = int((tables[:, 0].sum(axis=1) > 0).sum())

    def interval(values):
        if contributing < 2 or not len(values):
            return [None, None]
        order = values.argsort()
        cumulative = mass[order].cumsum()
        return values[order[np.searchsorted(cumulative, np.array([.025, .975]) * cumulative[-1])]].tolist()

    result = dict(attempts=failures + successes, failures=failures, games=contributing,
                  draws=int(weights.sum()), valid_draws=int(mass.sum()))
    base = .5 * (int(tp[0]) / failures + int(tn[0]) / successes) if failures and successes else None
    for i, name in enumerate(RULES):
        sensitivity = int(tp[i]) / failures if failures else None
        specificity = int(tn[i]) / successes if successes else None
        score = .5 * (sensitivity + specificity) if failures and successes else None
        result[name] = dict(
            warned=int(tp[i] + fp[i]), tp=int(tp[i]), fp=int(fp[i]), tn=int(tn[i]), fn=int(fn[i]),
            sensitivity=sensitivity, specificity=specificity, balanced_accuracy=score,
            ci=interval(ba[:, i]), delta_ci=interval(ba[:, i] - ba[:, 0]),
            delta=None if score is None else score - base)
    return result


def _switches(games):
    """Partition original proposals by the veto and the recorded receiver, if supported."""
    result = {}
    for key in ("all", "kept", "vetoed"):
        result[key] = dict(switches=0, missing=0)
        for option in ("proposal", "reference", "other"):
            result[key][option] = dict(attempts=0, failures=0)
    for game in games:
        ix = np.asarray(game["ix"])
        y = np.asarray(game["failure"])
        played = np.flatnonzero(game["played"])
        if ix.shape != y.shape or np.unique(ix[played]).size != len(played):
            raise ValueError("Expected at most one supported recorded receiver per event")
        first, soft, primary = (np.asarray(game["decisions"][k]) for k in ("first", "soft", "primary"))
        for rows in (first, soft, primary):
            if (rows.ndim != 1 or rows.shape != first.shape or rows.dtype.kind not in "iu"
                    or (rows < 0).any() or (rows >= len(ix)).any()):
                raise ValueError("Invalid decision indices")
        if (len(np.unique(ix[first])) != len(first) or (ix[first] != ix[soft]).any()
                or ((primary != first) & (primary != soft)).any()):
            raise ValueError("Expected one aligned reference, proposal and veto per decision")
        actual = dict(zip(ix[played], played))
        for ref, proposal, selected in zip(first, soft, primary):
            if ref == proposal:
                continue
            row = actual.get(ix[ref])
            for key in ("all", "kept" if selected == proposal else "vetoed"):
                group = result[key]
                group["switches"] += 1
                if row is None:
                    group["missing"] += 1
                    continue
                name = "proposal" if row == proposal else "reference" if row == ref else "other"
                group[name]["attempts"] += 1
                group[name]["failures"] += int(y[row])
    return result


def evaluate(games):
    """Compare absolute warnings on common attempts, independent of the relative veto."""
    tables = np.stack([_counts(game) for game in games])
    result = {name: _summary(tables[:, i]) for i, name in enumerate(GROUPS)}
    with_policy = ["decisions" in game for game in games]
    if any(with_policy):
        if not all(with_policy):
            raise ValueError("Separate games with and without decisions")
        result["switches"] = _switches(games)
    result["notes"] = [
        "Positive means recorded incompletion, which can have causes other than interception.",
        "All rules grade the same supported attempts. Long means release distance >25 m.",
        "Warnings use gap <=1.8 m at 0.8 s, gap <=1.8 m or outside at arrival, or path <=0.7 m. "
        "Joint combines arrival and path warnings. It excludes the relative veto.",
        "Deltas compare pooled balanced accuracy with 0.8 s. Paired match intervals use only "
        "draws containing both outcomes. Intervals require at least two contributing matches.",
        "Switch counts describe recorded choices. Missing means no supported recorded receiver. "
        "The data cannot identify what would have happened on an unplayed pass.",
    ]
    return result
