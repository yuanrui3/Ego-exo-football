"""Rebuild in memory and compare all saved scores. Do not write checkpoints."""
import json
from dataset import HERE, PRIVATE, SPEC, read, sha, validate, np, fingerprint
from models import fit, score, threadpool_limits
from study import load, summarize_games, contrast


def main():
    validate()
    saved = json.loads((HERE/"metrics.json").read_bytes())
    info = json.loads((PRIVATE/"fit.json").read_bytes())
    assert saved["extraction"] == fingerprint()
    for name, digest in saved["sources"].items():
        if sha(HERE/name) != digest:
            raise ValueError("Source changed since scoring")
    assert saved["fit"]["models_sha256"] == sha(PRIVATE/"models.joblib")
    games = {}
    with threadpool_limits(limits=1):
        obj, rerun = fit()
        for k in rerun:
            assert json.loads(json.dumps(rerun[k])) == info[k], k
        print("Refit matches training receipt", flush=True)
        for mid in SPEC["development"] + SPEC["replay"]:
            d, _ = read(mid)
            pred = score(obj, d["columns"], d["x"], d["historical"], d["early"])
            with np.load(PRIVATE/f"scores_{mid}.npz") as saved_scores:
                assert set(pred) == set(saved_scores.files)
                for k, arr in pred.items():
                    np.testing.assert_allclose(arr, saved_scores[k], rtol=0., atol=1e-12, equal_nan=True)
            games[mid] = load(mid, info)
    per_game = {m:summarize_games([g],info) for m,g in games.items()}
    def ordinary(v):
        return json.loads(json.dumps(v,default=lambda x:x.item(),allow_nan=False))
    assert ordinary(per_game) == saved["by_game"]
    for group in ("development","replay","six_closed"):
        ids = saved[group]["matches"]
        result = summarize_games([games[i] for i in ids], info)
        checks = contrast([per_game[i] for i in ids], result)
        assert ordinary(result) == saved[group]["pooled"]
        assert ordinary(checks) == saved[group]["comparison"]
    print("Ten games, all predictions and primary tables reproduced")


if __name__ == "__main__":
    main()
