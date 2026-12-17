"""Record development selection and the exact files that will score the evaluation cohort."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = (
    "protocol.json", "scan_prior.py", "geometry.py", "snapshot.py", "downstream.py", "freeze_run.py",
    "private/scan_prior.npz", "private/scan_prior_fit.json", "private/downstream/probes.joblib",
    "downstream_development.json",
)
PARENT = ROOT.parent / "ego_pose_pass_ssl_20261203T051528Z"
PARENT_FILES = ("src/skillcorner_io.py", "src/downstream_pipeline.py", "src/visibility_and_pose.py",
                "src/ssl_models.py", "results/freeze_manifest.json", "protocol.json")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def selected_mode():
    dev = json.loads((ROOT / "downstream_development.json").read_text(encoding="utf-8"))
    candidates = ("head", "torso", "head_wide")
    best = min(candidates, key=lambda mode: dev["pooled"][mode]["hybrid_ssl_rel_hgb"]["nll"])
    if dev["selected_mode"] != best or dev["probe_sha256"] != digest(ROOT / "private/downstream/probes.joblib"):
        raise ValueError("Development selection or probe digest mismatch")
    return best


def verify_freeze(path=None):
    manifest = json.loads(Path(path or ROOT / "freeze.json").read_text(encoding="utf-8"))
    for folder, files, field in ((ROOT, FILES, "sha256"), (PARENT, PARENT_FILES, "parent_sha256")):
        for name in files:
            if digest(folder / name) != manifest[field][name]:
                raise ValueError(f"Frozen input has changed: {name}")
    if selected_mode() != manifest["selected_mode"]:
        raise ValueError("Unexpected development selection")
    return manifest


def main():
    path = ROOT / "freeze.json"
    if path.exists():
        print("Verified existing freeze", verify_freeze()["selected_mode"])
        return
    payload = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "selected_mode": selected_mode(),
        "selection_endpoint": "Pooled hybrid pass-incompletion development log loss, minimized",
        "evaluation_match_ids": [1996435, 2016236, 2017461],
        "sha256": {name: digest(ROOT / name) for name in FILES},
        "parent_sha256": {name: digest(PARENT / name) for name in PARENT_FILES},
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    print("Verified freeze", verify_freeze()["selected_mode"], payload["frozen_utc"])


if __name__ == "__main__":
    main()
