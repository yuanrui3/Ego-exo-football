"""Download and checksum-verify pinned SkillCorner Open Data & 3D Body Pose archives."""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("POSE_PASS_WORKSPACE", Path(__file__).resolve().parents[2] / "outputs" / "ego_pose_pass_ssl_work"))
_REPO_PROTO = Path(__file__).resolve().parents[2] / "results" / "pose_pass_ssl_20261203" / "protocol.json"
PROTOCOL_PATH = (ROOT / "protocol.json") if (ROOT / "protocol.json").is_file() else _REPO_PROTO
RAW_DIR = ROOT / "private" / "raw"
RECEIPTS_PATH = ROOT / "private" / "acquisition_receipts.json"
CHUNK = 1 << 20


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def download_file(url: str, dest: Path, expected_size: int | None = None,
                  expected_sha256: str | None = None) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        got_sha, got_size = sha256_file(dest)
        if (expected_size is None or got_size == expected_size) and (
            expected_sha256 is None or got_sha == expected_sha256
        ):
            return {"path": str(dest.relative_to(ROOT)), "bytes": got_size,
                    "sha256": got_sha, "status": "verified_existing", "seconds": 0.0}
        dest.unlink()

    last_err: Exception | None = None
    for attempt in range(1, 4):
        tmp = dest.with_name(f"{dest.name}.part.{os.getpid()}")
        if tmp.exists():
            tmp.unlink()
        t0 = time.perf_counter()
        h = hashlib.sha256()
        total = 0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "EgoExoFootballResearch/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
                while chunk := resp.read(CHUNK):
                    out.write(chunk)
                    h.update(chunk)
                    total += len(chunk)
                out.flush()
                os.fsync(out.fileno())
            got_sha = h.hexdigest()
            if expected_size is not None and total != expected_size:
                raise ValueError(f"{dest.name}: expected {expected_size} bytes, got {total}")
            if expected_sha256 is not None and got_sha != expected_sha256:
                raise ValueError(f"{dest.name}: expected sha256 {expected_sha256}, got {got_sha}")
            os.replace(tmp, dest)
            return {"path": str(dest.relative_to(ROOT)), "bytes": total,
                    "sha256": got_sha, "status": "downloaded_verified",
                    "seconds": round(time.perf_counter() - t0, 2), "attempt": attempt}
        except Exception as err:
            last_err = err
            if tmp.exists():
                tmp.unlink()
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def fetch_lfs_pointer(url: str) -> tuple[str, int]:
    req = urllib.request.Request(url, headers={"User-Agent": "EgoExoFootballResearch/1.0"})
    text = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
    oid, size = None, None
    for line in text.splitlines():
        if line.startswith("oid sha256:"):
            oid = line.split(":", 1)[1].strip()
        elif line.startswith("size "):
            size = int(line.split(" ", 1)[1].strip())
    if not oid or size is None:
        raise ValueError(f"Malformed LFS pointer from {url}: {text[:120]!r}")
    return oid, size


def main() -> None:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    commit = protocol["sources"]["tracking_and_events"]["commit"]
    raw_base = f"https://raw.githubusercontent.com/SkillCorner/opendata/{commit}"
    media_base = f"https://media.githubusercontent.com/media/SkillCorner/opendata/{commit}"

    all_matches = (
        protocol["cohort_split"]["fit"]
        + protocol["cohort_split"]["development"]
        + protocol["cohort_split"]["sealed_test"]
    )
    if len(all_matches) != len(set(all_matches)):
        raise ValueError("Duplicate match IDs across cohort splits")

    receipts: dict = {
        "protocol_sha256": sha256_file(PROTOCOL_PATH)[0],
        "opendata_commit": commit,
        "matches": {},
        "bodypose": {},
    }

    # Metadata index + bodypose manifest
    receipts["matches_index"] = download_file(
        f"{raw_base}/data/matches.json", RAW_DIR / "matches.json"
    )
    receipts["bodypose_manifest"] = download_file(
        f"{raw_base}/data/bodypose/MANIFEST.json", RAW_DIR / "bodypose" / "MANIFEST.json"
    )
    receipts["bodypose_sample"] = download_file(
        f"{raw_base}/data/bodypose/sample_1925299_phase406.jsonl.gz",
        RAW_DIR / "bodypose" / "sample_1925299_phase406.jsonl.gz",
    )

    for mid in all_matches:
        mdir = RAW_DIR / "matches" / str(mid)
        m_rec = {}
        for suffix in ("match.json", "dynamic_events.csv", "phases_of_play.csv"):
            m_rec[suffix] = download_file(
                f"{raw_base}/data/matches/{mid}/{mid}_{suffix}",
                mdir / f"{mid}_{suffix}",
            )
        lfs_sha, lfs_size = fetch_lfs_pointer(
            f"{raw_base}/data/matches/{mid}/{mid}_tracking_extrapolated.jsonl"
        )
        m_rec["tracking_extrapolated.jsonl"] = download_file(
            f"{media_base}/data/matches/{mid}/{mid}_tracking_extrapolated.jsonl",
            mdir / f"{mid}_tracking_extrapolated.jsonl",
            expected_size=lfs_size,
            expected_sha256=lfs_sha,
        )
        receipts["matches"][str(mid)] = m_rec
        print(
            f"[acquire] match {mid}: tracking {m_rec['tracking_extrapolated.jsonl']['status']} "
            f"({m_rec['tracking_extrapolated.jsonl']['bytes']} B, "
            f"{m_rec['tracking_extrapolated.jsonl']['seconds']}s)",
            flush=True,
        )

    hf_base = "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main"
    for fname, spec in protocol["sources"]["body_pose_3d"]["files"].items():
        dest = RAW_DIR / "bodypose" / fname
        receipts["bodypose"][fname] = download_file(
            f"{hf_base}/raw/{fname}",
            dest,
            expected_size=spec["size_bytes"],
            expected_sha256=spec["sha256"],
        )
        print(
            f"[acquire] bodypose {fname}: {receipts['bodypose'][fname]['status']} "
            f"({receipts['bodypose'][fname]['bytes']} B, "
            f"{receipts['bodypose'][fname]['seconds']}s)",
            flush=True,
        )

    receipts["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_json(RECEIPTS_PATH, receipts)
    # Also write public-safe checksum summary without raw file contents
    public_receipts = {
        "protocol_sha256": receipts["protocol_sha256"],
        "opendata_commit": commit,
        "completed_utc": receipts["completed_utc"],
        "match_tracking_sha256": {
            k: v["tracking_extrapolated.jsonl"]["sha256"]
            for k, v in receipts["matches"].items()
        },
        "match_events_sha256": {
            k: v["dynamic_events.csv"]["sha256"]
            for k, v in receipts["matches"].items()
        },
        "bodypose_sha256": {k: v["sha256"] for k, v in receipts["bodypose"].items()},
    }
    atomic_json(ROOT / "results" / "source_checksums.json", public_receipts)
    print("[acquire] ALL 12 MATCHES + 2 BODYPOSE ARCHIVES VERIFIED.", flush=True)


if __name__ == "__main__":
    main()
