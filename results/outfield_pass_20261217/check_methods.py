"""Run selected synthetic studies using the published pose package in the historical folder layout."""
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCAN = "ego_scan_prior_20261208T040349Z"
SEVEN = "outfield_remaining_20261208T045439Z"
PARENT = "ego_pose_pass_ssl_20261203T051528Z"
# These experiments were originally standalone. Separate tests sharing a module name.
BATCHES = [
    [f"{SCAN}/test_scan_prior.py", f"{SCAN}/test_geometry.py", f"{SCAN}/test_snapshot.py",
     f"{SEVEN}/test_summarize.py", "pff_match_check_3812/test_summarize_frozen.py",
     "contact_audit_2006229/test_score.py", "pass_research/test_policy.py",
     "pass_research/test_physics.py", "pass_research/test_tactics.py",
     "pass_research/test_value_labels.py", "receiver_value/test_outcomes.py"],
    ["lane_timing/test_geometry.py", "phase3/test_phase3.py"],
]


def main():
    with TemporaryDirectory(prefix="football-public-") as tmp:
        root = Path(tmp)
        archive = root / PARENT
        (archive / "src").mkdir(parents=True)
        # Only source modules and a public split specification are needed.
        for p in (REPO / "src/pose_pass_ssl").glob("*.py"):
            copyfile(p, archive / "src" / p.name)
        protocol = REPO / "results/pose_pass_ssl_20261203/protocol.json"
        pin = json.loads((HERE / SCAN / "freeze.json").read_bytes())["parent_sha256"]["protocol.json"]
        # The historical digest used a Windows checkout of a Git LF text file.
        pinned = protocol.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if sha256(pinned).hexdigest() != pin:
            raise ValueError("Unexpected pose protocol")
        (archive / "protocol.json").write_bytes(pinned)
        folders = {path.split("/")[0] for batch in BATCHES for path in batch}
        folders.update(["raw_margin_external", "stale_lane_replay",
                        "research_20261214/p0", "research_20261214/p2"])
        for folder in sorted(folders):
            dst = root / folder
            dst.mkdir(parents=True, exist_ok=True)
            for p in (HERE / folder).glob("*.py"):
                copyfile(p, dst / p.name)
            for name in ("protocol.json", "baseline_lock.json"):
                if (HERE / folder / name).is_file():
                    copyfile(HERE / folder / name, dst / name)
        for batch in BATCHES:
            subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            *batch], cwd=root, check=True)


if __name__ == "__main__":
    main()
