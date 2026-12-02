"""Double-chroot + seccomp + uid 65534 sealed hidden verifier for Experiment 5.

Directly mirrors experiment3/src/seal_container.py inside the DSW root container:
- Copies only experiment5/candidate_lock.json, experiment3/dataset/hidden/evaluation.json,
  and experiment3/src/{execute.py,isolation.py,score_sealed.py} into an isolated chroot jail.
- Reuses verified experiment3/formal/hidden_results/*.json for identical program hashes.
- Scores every new distinct candidate hash ONCE under seccomp network denial and uid 65534.
- Writes cryptographic verifier receipt `experiment5/sealed_verifier.json`.
"""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parent
REPO = EXP5.parent
EXP3 = REPO / "experiment3"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def copy_libs(binary, root):
    out = subprocess.check_output(["ldd", str(binary)], text=True)
    for path in re.findall(r"/\S+", out):
        src = Path(path)
        if not src.exists():
            continue
        dst = root / str(src).lstrip("/")
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src.resolve(), dst)


def seal():
    lock = EXP5 / "candidate_lock.json"
    data = EXP3 / "dataset" / "hidden" / "evaluation.json"
    assert lock.exists() and data.exists(), "Missing candidate_lock.json or hidden evaluation.json"

    inputs = [lock, data, *[EXP3 / "src" / n for n in ("execute.py", "isolation.py", "score_sealed.py")]]
    tag = hashlib.sha256("".join(sha(p) for p in inputs).encode()).hexdigest()
    jail = Path("/tmp") / ("a5e5-seal-" + tag[:16])
    for name in ("tmp", "app", "input", "output", "usr/bin", "usr/lib"):
        (jail / name).mkdir(parents=True, exist_ok=True)
    jail.chmod(0o755)
    (jail / "tmp").chmod(0o1777)

    exe = Path("/usr/bin/python3").resolve()
    version = subprocess.check_output([str(exe), "-c", 'import sys;print("%d.%d"%sys.version_info[:2])'], text=True).strip()
    py = jail / "usr/bin" / exe.name
    shutil.copy2(exe, py)
    lib = Path("/usr/lib") / ("python" + version)
    target = jail / "usr/lib" / lib.name
    if not target.exists():
        shutil.copytree(lib, target, ignore=shutil.ignore_patterns("__pycache__", "test", "tests", "tkinter", "ensurepip"))
    copy_libs(exe, jail)
    for p in (lib / "lib-dynload").glob("*.so"):
        copy_libs(p, jail)
    sec = Path("/lib/x86_64-linux-gnu/libseccomp.so.2")
    dest = jail / str(sec).lstrip("/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sec, dest)
    copy_libs(sec, jail)

    # Pre-seed output with already-verified experiment3 sealed results for identical source hashes
    lock_obj = json.loads(lock.read_text())
    exp3_hid = EXP3 / "formal" / "hidden_results"
    exp5_hid = EXP5 / "hidden_results"
    exp5_hid.mkdir(exist_ok=True)
    for h in lock_obj["sources"]:
        for prev in (exp5_hid / f"{h}.json", exp3_hid / f"{h}.json"):
            if prev.exists():
                shutil.copy2(prev, jail / "output" / f"{h}.json")
                break

    for src, name in [
        (lock, "input/candidate_lock.json"),
        (data, "input/questions.json"),
        *[(p, "app/" + p.name) for p in inputs[2:]],
    ]:
        q = jail / name
        if not q.exists():
            shutil.copy2(src, q)
        assert sha(q) == sha(src)
        q.chmod(0o444)

    spec = dict(
        sha256=tag,
        files={str(p.relative_to(REPO)): sha(p) for p in inputs},
        python=str(exe),
        isolation="DSW container, independent chroot, seccomp network denial; each question fresh empty chroot and uid 65534",
    )
    (EXP5 / "sealed_verifier.json").write_text(json.dumps(spec, indent=1))

    subprocess.run(
        ["/usr/sbin/chroot", str(jail), str(exe), "-I", "-S", "/app/score_sealed.py"],
        check=True,
        env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    for p in sorted((jail / "output").glob("*.json")):
        shutil.copy2(p, exp5_hid / p.name)
    assert {p.stem for p in exp5_hid.glob("*.json")} >= set(lock_obj["sources"])
    print(f"[seal_exp5] Verified {len(lock_obj['sources'])} sealed hidden results in {exp5_hid}", flush=True)


if __name__ == "__main__":
    seal()
