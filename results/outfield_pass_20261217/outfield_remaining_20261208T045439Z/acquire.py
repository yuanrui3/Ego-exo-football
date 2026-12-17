"""Download only the three pinned files needed for each registered match."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "private"
PROTOCOL = ROOT / "protocol.json"
SUFFIXES = ("match.json", "dynamic_events.csv", "tracking_extrapolated.jsonl")
RAW = "https://raw.githubusercontent.com/SkillCorner/opendata"
MEDIA = "https://media.githubusercontent.com/media/SkillCorner/opendata"


def hashes(path):
    size = path.stat().st_size
    sha = hashlib.sha256()
    git_blob = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
            git_blob.update(chunk)
    return sha.hexdigest(), git_blob.hexdigest(), size


def fetch_metadata(commit):
    repo = PRIVATE / "source-metadata.git"
    if not repo.exists():
        subprocess.run(["git", "init", "--quiet", "--bare", str(repo)], check=True)
    git = ["git", "-c", "credential.helper=", "-c", "credential.interactive=false", "-C", str(repo)]
    for name, value in (("url","https://github.com/SkillCorner/opendata.git"), ("promisor","true"), ("partialclonefilter","blob:none")):
        subprocess.run(git + ["config", f"remote.source.{name}", value], check=True)
    subprocess.run(git + ["fetch", "--quiet", "--no-tags", "--depth=1", "--filter=blob:none", "source", commit], check=True)
    return git


def acquire_match(mid, commit, git):
    folder = f"data/matches/{mid}"
    target = PRIVATE / "raw" / "matches" / str(mid)
    target.mkdir(parents=True, exist_ok=True)
    records = {}
    for suffix in SUFFIXES:
        name = f"{mid}_{suffix}"
        leaf = f"{folder}/{name}"
        oid = subprocess.check_output(git + ["rev-parse", f"{commit}:{leaf}"], text=True).strip()
        expected = None
        origin = RAW
        if suffix.startswith("tracking_"):
            pointer = subprocess.check_output(git + ["cat-file", "blob", oid])
            if hashlib.sha1(f"blob {len(pointer)}\0".encode() + pointer).hexdigest() != oid:
                raise ValueError(f"Invalid pointer for {name}")
            fields = dict(line.split(" ", 1) for line in pointer.decode().splitlines())
            if fields["version"] != "https://git-lfs.github.com/spec/v1":
                raise ValueError(f"Unexpected tracking storage for {name}")
            expected = (fields["oid"].removeprefix("sha256:"), int(fields["size"]))
            origin = MEDIA
        dest = target / name
        path = dest if dest.is_file() else dest.with_suffix(dest.suffix + ".part")
        if path != dest:
            request = urllib.request.Request(f"{origin}/{commit}/{leaf}", headers={"User-Agent":"EgoExoFootball-open-data-study"})
            with urllib.request.urlopen(request, timeout=90) as response, path.open("wb") as stream:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    stream.write(chunk)
        sha, blob, size = hashes(path)
        verified = (sha, size) == expected if expected is not None else blob == oid
        if not verified:
            raise ValueError(f"Pinned source mismatch: {name}")
        if path != dest:
            os.replace(path, dest)
        records[name] = {"sha256":sha, "bytes":size, "git_blob_sha1":oid}
    print(f"{mid}: verified {sum(r['bytes'] for r in records.values()):,} bytes", flush=True)
    return records


def main():
    cfg = json.loads(PROTOCOL.read_text())
    commit, mids = cfg["source_commit"], cfg["match_ids"]
    catalog = ROOT.parent / "ego_pose_pass_ssl_20261203T051528Z/private/raw/matches.json"
    if hashes(catalog)[0] != cfg["catalog_sha256"]:
        raise ValueError("Catalog hash mismatch")
    catalog_ids = {x["id"] for x in json.loads(catalog.read_text())}
    used = set(cfg["historical_cohort"]) | {cfg["previous_external_match"]}
    if set(mids) != catalog_ids - used or len(set(mids)) != len(mids):
        raise ValueError("Registration differs from unused catalog fixtures")
    receipt_path = ROOT / "source_receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt["source_commit"] != commit or receipt["protocol_sha256"] != hashes(PROTOCOL)[0]:
            raise ValueError("Receipt belongs to another registration")
        for mid in mids:
            for suffix in SUFFIXES:
                name = f"{mid}_{suffix}"
                row = receipt["files"][str(mid)][name]
                sha, _, size = hashes(PRIVATE / "raw" / "matches" / str(mid) / name)
                if (sha, size) != (row["sha256"], row["bytes"]):
                    raise ValueError(f"Source changed: {name}")
        print("Reverified original acquisition receipt.")
        return
    git = fetch_metadata(commit)
    files = {str(mid): acquire_match(mid, commit, git) for mid in mids}
    receipt = {"source_commit":commit, "protocol_sha256":hashes(PROTOCOL)[0],
               "verified_utc":datetime.now(timezone.utc).isoformat(), "files":files}
    tmp = receipt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, receipt_path)


if __name__ == "__main__":
    PRIVATE.mkdir(exist_ok=True)
    lock = PRIVATE / "acquisition.pid"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        main()
    finally:
        lock.unlink(missing_ok=True)
