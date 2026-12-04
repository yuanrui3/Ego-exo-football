"""Cross-platform takeover verification script for Codex (Cloud Linux/macOS & Windows Lab Desktop)."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

TAKEOVER_DIR = Path(__file__).resolve().parent
REPO_ROOT = TAKEOVER_DIR.parents[1]
LAB_ROOT_CANDIDATE = REPO_ROOT.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_repo_checkout() -> dict:
    checks: dict = {}

    # 1. Verify frozen release baseline configuration hash
    manifest_path = REPO_ROOT / "configs" / "backbone_release_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg_path = REPO_ROOT / manifest["canonical_configuration"]
    cfg_sha = sha256_file(cfg_path)
    if cfg_sha != manifest["canonical_configuration_sha256"]:
        raise AssertionError(f"Frozen baseline config SHA mismatch: {cfg_sha}")
    checks["frozen_release_config_sha256_ok"] = True

    # 2. Verify published flagship 3D pose & SSL study artifacts exist and are RESULTS_READY
    pose_res = REPO_ROOT / "results" / "pose_pass_ssl_20261203"
    required_pose = (
        "protocol.json",
        "mission_state.json",
        "scientific_report.md",
        "primary_comparison.csv",
        "all_results_summary.json",
        "gate1_data_audit.json",
        "gate2_pose_visibility_grounding.json",
        "freeze_manifest.json",
    )
    for fname in required_pose:
        if not (pose_res / fname).is_file():
            raise FileNotFoundError(f"Missing published pose_pass_ssl artifact: {pose_res / fname}")
    pose_state = json.loads((pose_res / "mission_state.json").read_text(encoding="utf-8"))
    if pose_state.get("status") != "RESULTS_READY":
        raise AssertionError(f"Unexpected pose_pass_ssl status: {pose_state.get('status')!r}")
    checks["published_pose_pass_ssl_ready"] = True

    # 3. Verify study_verdicts_ledger.csv has 15 canonical study rows
    ledger_path = TAKEOVER_DIR / "manifests" / "study_verdicts_ledger.csv"
    with ledger_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != 15:
        raise AssertionError(f"Expected 15 study ledger rows, got {len(rows)}")
    checks["study_ledger_rows"] = len(rows)

    # 4. Verify src.pose_pass_ssl imports cleanly
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import src.pose_pass_ssl.skillcorner_io  # noqa: F401
    import src.pose_pass_ssl.visibility_and_pose  # noqa: F401
    import src.pose_pass_ssl.ssl_models  # noqa: F401
    import src.pose_pass_ssl.downstream_pipeline  # noqa: F401
    checks["pose_pass_ssl_imports_ok"] = True

    # 5. If running on the Windows Lab Desktop with sibling workspaces present, verify all 15 local ZIPs & patches
    is_lab_desktop = (
        (LAB_ROOT_CANDIDATE / "ego_pose_pass_ssl_20261203T051528Z").is_dir()
        and (LAB_ROOT_CANDIDATE / "gk_shot_20261201T121453Z" / "clone").is_dir()
    )
    checks["environment_mode"] = "lab_desktop_with_local_workspaces" if is_lab_desktop else "clean_git_checkout"

    if is_lab_desktop:
        gk_clone = LAB_ROOT_CANDIDATE / "gk_shot_20261201T121453Z" / "clone"
        gk_patch = TAKEOVER_DIR / "patches" / "gk_cumulative_vs_34c9d20.patch"
        rev = subprocess.run(
            ["git", "-C", str(gk_clone), "apply", "--check", "--reverse", "--ignore-space-change", str(gk_patch)],
            capture_output=True, text=True,
        )
        if rev.returncode != 0:
            raise AssertionError(f"gk_cumulative_vs_34c9d20.patch failed reverse check: {rev.stderr}")
        checks["gk_cumulative_patch_verified"] = True

        verified_zips = 0
        for row in rows:
            zp = LAB_ROOT_CANDIDATE / Path(row["canonical_zip_rel_path"].replace("\\", "/"))
            if not zp.is_file():
                raise FileNotFoundError(f"Missing local handover ZIP: {zp}")
            if sha256_file(zp) != row["canonical_zip_sha256"]:
                raise AssertionError(f"SHA-256 mismatch on {zp}")
            with zipfile.ZipFile(zp, "r") as zf:
                if zf.testzip() is not None:
                    raise AssertionError(f"CRC failure on {zp}")
            verified_zips += 1
        checks["local_canonical_zips_verified"] = verified_zips

    checks["python_version"] = sys.version.split()[0]
    return checks


if __name__ == "__main__":
    print(json.dumps(verify_repo_checkout(), indent=2, sort_keys=True))
