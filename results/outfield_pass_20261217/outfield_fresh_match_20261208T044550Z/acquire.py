"""Fetch the registered public fixture and check every source file before evaluation."""
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
STUDY = json.loads((ROOT / "protocol.json").read_text())
COMMIT = STUDY["source_commit"]
MID = STUDY["match_id"]
API = "https://api.github.com/repos/SkillCorner/opendata"
FOLDER = f"data/matches/{MID}"
OUTPUT = ROOT / "private" / "raw" / "matches" / str(MID)


def open_url(url):
    request = urllib.request.Request(url, headers={"User-Agent": "EgoExoFootball-open-data-study"})
    return urllib.request.urlopen(request, timeout=90)


def get_json(url):
    with open_url(url) as response:
        return json.load(response)


def hashes(path):
    size = path.stat().st_size
    digest = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
            blob.update(chunk)
    return digest.hexdigest(), blob.hexdigest(), size


def source_index(names):
    try:
        entries = get_json(f"{API}/contents/{FOLDER}?ref={COMMIT}")
        return {row["name"]: row for row in entries}, None
    except urllib.error.HTTPError as error:
        if error.code not in (403, 429):
            raise
    # Public Git transport supplies the same pinned object IDs when REST is rate-limited.
    repo = ROOT / "private" / "source-metadata.git"
    git = ["git", "-c", "credential.helper=", "-c", "credential.interactive=false", "-C", str(repo)]
    if not repo.is_dir():
        subprocess.run(["git", "init", "--quiet", "--bare", str(repo)], check=True)
    url = "https://github.com/SkillCorner/opendata.git"
    subprocess.run(git + ["config", "remote.source.url", url], check=True)
    subprocess.run(git + ["config", "remote.source.promisor", "true"], check=True)
    subprocess.run(git + ["config", "remote.source.partialclonefilter", "blob:none"], check=True)
    subprocess.run(git + ["fetch", "--quiet", "--no-tags", "--depth=1", "--filter=blob:none", "source", COMMIT], check=True)
    index = {}
    for name in names:
        oid = subprocess.check_output(git + ["rev-parse", f"{COMMIT}:{FOLDER}/{name}"], text=True).strip()
        index[name] = {"sha": oid}
    return index, git


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    suffixes = ("match.json", "dynamic_events.csv", "tracking_extrapolated.jsonl")
    receipt_path = ROOT / "source_receipt.json"
    protocol_sha = hashes(ROOT / "protocol.json")[0]
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (receipt["source_commit"], receipt["match_id"], receipt["protocol_sha256"]) != (COMMIT, MID, protocol_sha):
            raise ValueError("Existing source receipt belongs to a different registration")
        for suffix in suffixes:
            name = f"{MID}_{suffix}"
            sha, _, size = hashes(OUTPUT / name)
            record = receipt["files"][name]
            if (sha, size) != (record["sha256"], record["bytes"]):
                raise ValueError(f"Source differs from original acquisition: {name}")
        print("Verified existing acquisition receipt", flush=True)
        return
    index, git = source_index([f"{MID}_{suffix}" for suffix in suffixes])
    records = {}
    for suffix in suffixes:
        name = f"{MID}_{suffix}"
        expected_blob = index[name]["sha"]
        tracking = suffix == "tracking_extrapolated.jsonl"
        if tracking:
            if git:
                pointer = subprocess.check_output(git + ["cat-file", "blob", expected_blob])
            else:
                meta = get_json(f"{API}/git/blobs/{expected_blob}")
                pointer = base64.b64decode(meta["content"])
            if hashlib.sha1(f"blob {len(pointer)}\0".encode() + pointer).hexdigest() != expected_blob:
                raise ValueError("Git LFS pointer digest mismatch")
            fields = dict(line.split(" ", 1) for line in pointer.decode().splitlines())
            expected_sha = fields["oid"].removeprefix("sha256:")
            expected_size = int(fields["size"])
            origin = "https://media.githubusercontent.com/media/SkillCorner/opendata"
        else:
            expected_sha = None
            expected_size = index[name].get("size")
            origin = "https://raw.githubusercontent.com/SkillCorner/opendata"
        dest = OUTPUT / name
        path = dest if dest.is_file() else dest.with_suffix(dest.suffix + ".part")
        if path != dest:
            url = f"{origin}/{COMMIT}/{FOLDER}/{name}"
            print(f"Downloading {name}", flush=True)
            with open_url(url) as response, path.open("wb") as stream:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    stream.write(chunk)
        sha, actual_blob, size = hashes(path)
        if (expected_size is not None and size != expected_size) or (sha != expected_sha if tracking else actual_blob != expected_blob):
            raise ValueError(f"Source verification failed: {name} ({size} bytes)")
        if path != dest:
            os.replace(path, dest)
        records[name] = {"bytes": size, "sha256": sha, "git_blob_sha1": expected_blob}
        print(f"Verified {name}", flush=True)
    receipt = {"match_id": MID, "source_commit": COMMIT, "files": records,
               "verified_utc": datetime.now(timezone.utc).isoformat(),
               "protocol_sha256": protocol_sha}
    tmp = receipt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, receipt_path)


if __name__ == "__main__":
    private = ROOT / "private"
    private.mkdir(exist_ok=True)
    lock = private / "acquisition.pid"
    with lock.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    try:
        main()
    finally:
        lock.unlink(missing_ok=True)
