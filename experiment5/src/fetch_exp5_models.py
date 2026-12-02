"""Fast parallel hf-mirror.com downloader with SHA-256 verification into /dev/shm/a5_models.

Downloads large 14B/30B models into RAM disk so they never consume rootfs disk space.
"""
import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def download_file(item):
    dest, url, size, digest = item
    if dest.exists() and dest.stat().st_size == size:
        if not digest:
            print(f"[skip] {dest.name}", flush=True)
            return
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == digest:
                print(f"[verified] {dest.name}", flush=True)
                return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".partial")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "5", "--connect-timeout", "15", "-C", "-", "-o", str(part), url],
        check=True,
    )
    assert part.stat().st_size == size, f"size mismatch for {dest}: {part.stat().st_size} != {size}"
    if digest:
        with part.open("rb") as f:
            got = hashlib.file_digest(f, "sha256").hexdigest()
            assert got == digest, f"sha256 mismatch for {dest}: {got} != {digest}"
    part.replace(dest)
    print(f"[done] {dest.name} ({size / (1024**2):.1f} MiB)", flush=True)


def fetch_repo(repo_id, out_dir, mirror="https://hf-mirror.com", workers=6):
    meta = json.loads(
        subprocess.check_output(
            ["curl", "-fsSL", "--retry", "4", f"{mirror}/api/models/{repo_id}?blobs=true"]
        )
    )
    rev = meta["sha"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".repo_manifest.json").write_text(json.dumps({"repo_id": repo_id, "sha": rev}, indent=2))
    jobs = []
    for sib in meta["siblings"]:
        name = sib["rfilename"]
        if name.startswith(".") or name.endswith(".md"):
            continue
        size = sib.get("size")
        if not size:
            continue
        digest = (sib.get("lfs") or {}).get("sha256")
        url = f"{mirror}/{repo_id}/resolve/{rev}/{name}?download=true"
        jobs.append((out_dir / name, url, size, digest))
    print(f"[fetch] {repo_id}@{rev[:10]} -> {out_dir} ({len(jobs)} files)", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(download_file, jobs))
    print(f"[fetch] COMPLETE {repo_id}@{rev[:10]}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Download HF models via hf-mirror into /dev/shm with SHA-256 checks.")
    ap.add_argument("--repo", required=True, help="e.g. Qwen/Qwen2.5-Coder-14B-Instruct")
    ap.add_argument("--out", type=Path, required=True, help="Target directory, e.g. /dev/shm/a5_models/qwen25_coder_14b")
    ap.add_argument("--mirror", default="https://hf-mirror.com")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    fetch_repo(args.repo, args.out, mirror=args.mirror, workers=args.workers)


if __name__ == "__main__":
    main()
