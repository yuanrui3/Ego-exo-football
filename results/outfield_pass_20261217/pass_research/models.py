"""Fit both experiments once on the six authorized games and write private predictions."""
from dataset import HERE, PRIVATE, SPEC, PROBE, CV, read, validate, sha, np
from run import joblib, apply_temperature
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import json
import sys
import sklearn
from threadpoolctl import threadpool_limits

PARAM = dict(**SPEC["hgb"], random_state=SPEC["seed"])
PHYS = ("cv_", "motion_", "ground_", "air_")
RISK = {"refit": ("cv_",), "ground": PHYS[:-1], "full": PHYS}
VALUE = {"cv": ("cv_",), "hard": ("cv_", "old_"), "soft": ("cv_", "soft_"),
         "full": (*PHYS, "soft_", "context_")}
UTIL = ("reward", "reward_attack", "reward_safety")
BINARY = ("productive", "retained", "third_player", "return_pass", "shot",
          "prompt_loss", "danger_loss", "numerical_advantage", "switch")
COMPONENTS = (*BINARY, "pressure_relief", "bypassed", "support", "receiver_gap_m")


def factual(d):
    rows = np.flatnonzero(d["receivers"] == d["target_idx"][d["ix"]])
    ev = d["ix"][rows]
    if len(np.unique(ev)) != len(ev):
        raise ValueError("Duplicate factual observation")
    return rows, ev


def simple(x):
    length, space = x[:, 36:38].T
    return dict(distance=length[:, None], bins=np.c_[length, length <= 25, space > 1.8],
                continuous=np.c_[length, space])


def fit():
    records, groups, hashes = [], [], {}
    for mid in SPEC["fit"]:
        d, receipt = read(mid)
        hashes[mid] = receipt["sha256"]
        rows, ev = factual(d)
        assert len(rows) == len(d["x"]) == receipt["flow"]["attempts"]
        records.append(dict(x=d["x"][rows], **{k: d[k][ev] for k in ("incomplete", *UTIL, *COMPONENTS)}))
        groups.extend([mid]*len(rows))
        if len(records) == 1:
            columns = d["columns"].tolist()
        assert columns == d["columns"].tolist()
    assert columns[:38] == [*CV, "distance", "lane"]
    data = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    x, y, groups = data["x"], data["incomplete"], np.asarray(groups)
    model, temp = joblib.load(PROBE/"private/downstream/probes.joblib")["cv_physics_hgb"]
    result = dict(frozen=(model, temp), columns=columns, logit={}, risk={}, value={})
    info = dict(fit_hashes=hashes, columns=columns, fitted_rows=len(y), recorded_failures=int(y.sum()),
                cv_temperature=float(temp), calibrations={}, targets={},
                versions=dict(python=sys.version.split()[0], sklearn=sklearn.__version__, numpy=np.__version__))
    for name, z in simple(x).items():
        result["logit"][name] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(z, y)
    for name, prefixes in RISK.items():
        idx = [i for i, key in enumerate(columns) if key.startswith(prefixes)]
        z = x[:, idx]
        oof = np.full(len(y), np.nan)
        for mid in SPEC["fit"]:
            test = groups == mid
            fold = HistGradientBoostingClassifier(**PARAM).fit(z[~test], y[~test])
            oof[test] = fold.decision_function(z[test])
        assert np.isfinite(oof).all()
        cal = LogisticRegression(max_iter=1000).fit(oof[:, None], y)
        info["calibrations"][name] = dict(slope=float(cal.coef_[0, 0]), intercept=float(cal.intercept_[0]))
        result["risk"][name] = (idx, HistGradientBoostingClassifier(**PARAM).fit(z, y), cal)
    for target in (*UTIL, *COMPONENTS):
        obs = np.isfinite(data[target])
        if target in UTIL:
            assert np.array_equal(obs, np.isfinite(data["reward"]))
        info["targets"][target] = dict(n=int(obs.sum()), mean=float(data[target][obs].mean()))
        for name, prefixes in VALUE.items():
            if target not in UTIL and name not in ("hard", "full"):
                continue
            idx = [i for i, key in enumerate(columns) if key.startswith(prefixes)]
            reg = HistGradientBoostingRegressor(**PARAM).fit(x[obs][:, idx], data[target][obs])
            result["value"][target + "_" + name] = (idx, reg)
    return result, info


def frozen(models, x):
    model, temp = models["frozen"]
    return apply_temperature(model.predict_proba(x[:, :36])[:, 1], temp)


def risk(models, x):
    outputs = dict(frozen=frozen(models, x))
    for name, z in simple(x).items():
        outputs[name] = models["logit"][name].predict_proba(z)[:, 1]
    for name, (idx, clf, cal) in models["risk"].items():
        raw = clf.decision_function(x[:, idx])
        outputs[name] = cal.predict_proba(raw[:, None])[:, 1]
        if name == "full":
            outputs["raw"] = clf.predict_proba(x[:, idx])[:, 1]
    return outputs


def score(models, columns, x, historical, early):
    if models["columns"] != columns.tolist():
        raise ValueError("Input features changed")
    pred = {f"risk_{k}": v for k, v in risk(models, x).items()}
    pred["historical"] = frozen(models, historical)
    obs = np.isfinite(early).all(axis=1)
    for k, v in risk(models, early[obs]).items():
        out = np.full(len(early), np.nan)
        out[obs] = v
        pred["early_"+k] = out
    for k, (idx, reg) in models["value"].items():
        v = reg.predict(x[:, idx])
        pred[k] = np.clip(v, 0., 1.) if k.rsplit("_", 1)[0] in BINARY else v
    return pred


def main():
    validate()
    with threadpool_limits(limits=1):
        models, info = fit()
        print(f"Locked fits on {info['fitted_rows']} passes", flush=True)
        joblib.dump(models, PRIVATE/"models.joblib", compress=3)
        info.update(models_sha256=sha(PRIVATE/"models.joblib"), source_sha256=sha(HERE/"models.py"),
                    games={})
        for mid in SPEC["development"] + SPEC["replay"]:
            d, receipt = read(mid)
            pred = score(models, d["columns"], d["x"], d["historical"], d["early"])
            path = PRIVATE/f"scores_{mid}.npz"
            np.savez(path, **pred)
            info["games"][mid] = dict(inputs=receipt["sha256"], scores=sha(path))
    (PRIVATE/"fit.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf8")
    print("Saved predictions on development and replay groups")


if __name__ == "__main__":
    main()
