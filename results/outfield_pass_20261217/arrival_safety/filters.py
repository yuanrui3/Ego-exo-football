"""Predeclared risk checks. Only pre-release inputs may enter decision functions."""
from inputs import SPEC, np
import policy
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

MODELS = ("static_model","timed_model")
MATCHED = ("old_gap","shortest","risk_increment","gap_advantage")
BASE = ("log_distance","log_lane","opponents","age_s","opponent_age_s")
EXTRA = ("log_arrival","log_path","inside","log_worst_arrival","log_worst_path")


def matrix(x, arm):
    if arm not in MODELS:
        raise ValueError("Unknown projection")
    cols = [np.log1p(x["distance"]),np.log1p(x["lane"]),x["opponents"],x["age_s"],x["opponent_age_s"]]
    if arm == "timed_model":
        cols.extend([np.log1p(x["arrival"]),np.log1p(x["path"]),x["inside"]])
        for name in ("arrival","path"):
            cols.append(np.log1p(np.minimum.reduce([x[name+s] for s in ("","_early","_late")])))
    return np.column_stack(cols)


def fit(games):
    if [g["mid"] for g in games] != SPEC["fit"]:
        raise ValueError("Fitting is restricted to the six original training games")
    y = np.concatenate([g["grades"]["clear"] for g in games])
    keep = np.isfinite(y)
    models = {}
    receipt = dict(n=int(keep.sum()),missing=int((~keep).sum()),clear=int(y[keep].sum()))
    for arm in MODELS:
        z = np.vstack([matrix(g["x"],arm) for g in games])
        model = make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000))
        model.fit(z[keep], y[keep])
        models[arm] = model
        names = BASE if arm == MODELS[0] else BASE+EXTRA
        receipt[arm] = dict(features=names, scales=model[0].scale_.tolist(),means=model[0].mean_.tolist(),
                            intercept=float(model[1].intercept_[0]), coefficients=model[1].coef_[0].tolist())
    return models,receipt


def predict(models,x):
    return {name:clf.predict_proba(matrix(x,name))[:,1] for name,clf in models.items()}


def gates(x,p,reference):
    """Reference gives the minimum-risk row in the same menu for each candidate."""
    def relative(s):
        a = x["arrival"+s]
        return ((x["inside"+s]==1) & (a>1.8) & (a>=a[reference]) & (x["path"+s]>.7))
    floor = (x["arrival"]>1.8) & (x["inside"]==1)
    path = x["path"]>.7
    primary = relative("")
    return dict(absolute=floor, joint=floor & path,
                relative=floor & (x["arrival"]>=x["arrival"][reference]),
                primary=primary, robust=primary & relative("_early") & relative("_late"),
                static_model=p["static_model"]>=np.maximum(.5,p["static_model"][reference]),
                timed_model=(p["timed_model"]>=np.maximum(.5,p["timed_model"][reference])) &
                            (x["inside"]==1) & path)


def decide(ix,risk,value,x,p):
    """No target, future, label, or retrospective grade argument. Preserve original order."""
    original = policy.choose(ix,risk,x["lane"],x["distance"],value,value)
    first, soft = original["first"],original["hard"]
    ref = np.arange(len(ix))
    idx,counts = np.unique(ix,return_counts=True)
    if (np.diff(ix)<0).any() or not np.array_equal(ix[first],idx[counts>=2]):
        raise ValueError("Mismatched menu order")
    ref[np.isin(ix,idx[counts>=2])] = np.repeat(first,counts[counts>=2])
    masks = gates(x,p,ref)
    decisions = dict(first=first,soft=soft)
    for arm,ok in masks.items():
        decisions[arm] = np.where(ok[soft],soft,first)
    # Secondary policy evaluates safety before maximizing utility, permitting
    # a different eligible receiver when the original top proposal fails.
    lane = np.where(masks["primary"],x["lane"],0.)
    rerank = policy.choose(ix,risk,lane,x["distance"],value,value)
    decisions["screen_first"] = rerank["hard"]
    assert np.array_equal(rerank["first"],first)
    # Same within-game counts. Only the primary switch count, never an
    # observed outcome, is used to form each retrospective comparator.
    n = int((decisions["primary"] != first).sum())
    changes = np.flatnonzero(soft != first)
    scores = [x["lane"][soft],-x["distance"][soft],risk[first]-risk[soft],
              x["arrival"][soft]-x["arrival"][first]]
    for key,score in zip(MATCHED,scores):
        chosen = changes[np.argsort(-score[changes],kind="stable")[:n]]
        out = first.copy()
        out[chosen] = soft[chosen]
        decisions[key] = out
    for name,a in decisions.items():
        change = first != a
        assert np.array_equal(ix[first],ix[a])
        assert np.all(risk[a[change]] <= np.minimum(.2, risk[first[change]]+.05))
        assert np.all(x["lane"][a[change]]>1.8)
        if name in MATCHED:
            assert change.sum()==n
        if name!="screen_first":
            assert np.all(a[change]==soft[change])
    return decisions,original["size"]
