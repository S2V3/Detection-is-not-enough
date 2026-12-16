"""
nm_store.py -- store plumbing for the camera-ready runs: restore, checkpoint, shard, merge.

Why not autopush.py: it counts ONE file (results.jsonl). A chained job writes
results.jsonl, then mpv_probes.jsonl, then baselines.jsonl into the same store,
and mpv_autopush exists only because counting the wrong file silently stopped
checkpoints once already. Here the measure of progress is the total number of
JSON lines across EVERY *.jsonl in the store, which only ever grows, whatever
stage is running. One shared clone of the results branch serves every pusher in
the notebook, guarded by a lock, so two GPU lanes never run git at the same time.

    (results go to Detection-is-not-enough: see WHERE RESULTS GO below)
    restore(run, dest, token)        newest/biggest results/store_<run>_* -> dest
    restore_dir(name, dest, token)   an exact results/<name> directory -> dest
    Pusher(store, run, token).start() / .stop()   (.stop() also publishes to main)
    publish_main(src, name, token)   a finished store -> results/<name>/ on main
    merge(shard_dirs, dest)          concatenate shard stores (dedup by key)
    subset(src, dest, n)             first n rows by id, and everything keyed to them
"""
from __future__ import annotations

import datetime
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

# [FIX 2026-12] WHERE RESULTS GO.
#   every 10 minutes  -> the `results` BRANCH of Detection-is-not-enough
#                        (results/store_<run>_inprogress, plus _final_<stamp> at the end)
#   when a run ends   -> ALSO copied once to results/<run>/ on MAIN, so the repo's
#                        front page shows finished results only (FADE_PUBLISH_MAIN=0 turns
#                        this off)
#   reading old runs  -> the Llama-2 stores the paper used live on fade's `results`
#                        branch. restore_dir(<exact name>) looks in Detection-is-not-enough
#                        first and falls back to that archive (read-only, no token
#                        needed); restore(<run>) does so only with archive=True.
# Override with FADE_RESULTS_REPO / FADE_RESULTS_BRANCH / FADE_ARCHIVE_REPO.
REPO_URL = os.environ.get("FADE_RESULTS_REPO", "github.com/S2V3/Detection-is-not-enough.git")
BRANCH = os.environ.get("FADE_RESULTS_BRANCH", "results")
MAIN_BRANCH = os.environ.get("FADE_MAIN_BRANCH", "main")
PUBLISH_MAIN = os.environ.get("FADE_PUBLISH_MAIN", "1") != "0"
ARCHIVE_URL = os.environ.get("FADE_ARCHIVE_REPO", "github.com/S2V3/fade.git")
WORK = Path(os.environ.get("NM_WORK", "/kaggle/working"))
CLONE = WORK / "_nm_results"
ARCHIVE_CLONE = WORK / "_nm_archive"
MAIN_CLONE = WORK / "_nm_main"
_LOCK = threading.Lock()
# [FIX 2026-12b] set when GitHub saving has failed for MAX_FAIL_MIN minutes in a row:
# nm_jobs stops the GPU job then, so hours are never spent on a run nobody can resume.
BROKEN = threading.Event()
MAX_FAIL_MIN = float(os.environ.get("FADE_PUSH_MAX_FAIL_MIN", "30"))
STATUS = {}                      # run -> one-line state of its last GitHub save
DONE_FILE = "_DONE.json"         # written into a store when its job FINISHED


def mark_done(store, **info):
    """Mark a store finished. The marker travels to GitHub with the store, so a new
    session sees the job is complete and skips it without loading the model."""
    Path(store).mkdir(parents=True, exist_ok=True)
    (Path(store) / DONE_FILE).write_text(json.dumps(
        {"finished": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **info}, indent=1))


def is_done(store) -> bool:
    return (Path(store) / DONE_FILE).exists()


def status_lines():
    return [f"{k}: {v}" for k, v in sorted(STATUS.items())] or ["(no GitHub save yet)"]

# rows are de-duplicated on these keys when shards are merged
DEDUP_KEYS = {
    "results.jsonl": lambda d: (d.get("id"), d.get("phase"), d.get("iter"),
                                (d.get("trace") or "")[:80]),
    "mpv_probes.jsonl": lambda d: (d.get("id"), d.get("perturbed_question")),
    "baselines.jsonl": lambda d: (d.get("id"), d.get("arm")),
    "placebo.jsonl": lambda d: (d.get("id"), d.get("arm")),
}


def _run(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def jsonl_lines(store) -> int:
    """Progress measure: non-empty lines over every *.jsonl in the store."""
    n = 0
    p = Path(store)
    if not p.is_dir():
        return 0
    for f in p.glob("*.jsonl"):
        with open(f, errors="replace") as fh:
            n += sum(1 for ln in fh if ln.strip())
    return n


def _sanitise_copy(src, dst):
    """Copy a store, dropping torn (half-written) JSON lines from every *.jsonl."""
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    dropped = 0
    for f in Path(dst).glob("*.jsonl"):
        good = []
        for ln in open(f, errors="replace"):
            if not ln.strip():
                continue
            try:
                json.loads(ln)
                good.append(ln if ln.endswith("\n") else ln + "\n")
            except Exception:
                dropped += 1
        f.write_text("".join(good))
    return dropped


def _auth(url, token):
    # [FIX 2026-12] token as the PASSWORD (any user name): accepted for classic and
    # fine-grained tokens alike. 'https://<token>@...' can be refused for the latter.
    return f"https://fade:{token}@{url}" if token else f"https://{url}"


def _hide(text, token):
    return (text or "").replace(token, "***") if token else (text or "")


def check_write(token) -> bool:
    """[FIX 2026-12] Prove at the START of a run that the token can write to the
    results repo: push a one-line heartbeat to the results branch. Prints GitHub's
    reason if not. Hours of GPU time must never depend on an untested token."""
    if not token:
        print("  [nm_store] GitHub saving OFF: no token")
        return False
    try:
        with _LOCK:
            c = _clone(token, refresh=True)
            (c / "results").mkdir(exist_ok=True)
            (c / "results" / "_heartbeat.txt").write_text(
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
            _run(["git", "add", "-A", "results"], cwd=c)
            _run(["git", "commit", "-q", "-m", "heartbeat"], cwd=c)
            p = _run(["git", "push", "origin", f"HEAD:{BRANCH}"], cwd=c)
    except Exception as e:
        print(f"  [nm_store] !! GitHub WRITE TEST FAILED: {_hide(str(e), token)}")
        return False
    if p.returncode:
        print(f"  [nm_store] !! GitHub WRITE TEST FAILED: {_hide(p.stderr, token).strip()[:400]}\n"
              f"     The token must have access to {REPO_URL.split('/', 1)[1].removesuffix('.git')} "
              f"with Contents: Read and write.")
        return False
    print(f"  [nm_store] GitHub write test OK -> {REPO_URL}, branch '{BRANCH}'")
    return True


def _git_identity(c):
    _run(["git", "config", "user.email", "fade@kaggle"], cwd=c)
    _run(["git", "config", "user.name", "fade"], cwd=c)


def _clone(token, refresh=False, url=None, dest=None, branch=None):
    """A depth-1 clone of `branch` of `url` in `dest`. If the branch does not exist
    yet (first run on Detection-is-not-enough), start it as an empty orphan branch;
    the first push creates it on GitHub."""
    url, dest, branch = url or REPO_URL, Path(dest or CLONE), branch or BRANCH
    if (dest / ".git").is_dir():
        if refresh:
            f = _run(["git", "fetch", "--depth", "1", "origin", branch], cwd=dest)
            if f.returncode == 0:
                _run(["git", "reset", "--hard", f"origin/{branch}"], cwd=dest)
        return dest
    shutil.rmtree(dest, ignore_errors=True)
    r = _run(["git", "clone", "--depth", "1", "--branch", branch, _auth(url, token), str(dest)])
    if r.returncode:
        if "not found in upstream" not in r.stderr and "Remote branch" not in r.stderr:
            raise RuntimeError(f"clone of {url}@{branch} failed: {_hide(r.stderr, token).strip()[:200]}")
        dest.mkdir(parents=True)
        _run(["git", "init", "-q"], cwd=dest)
        _run(["git", "remote", "add", "origin", _auth(url, token)], cwd=dest)
        _run(["git", "checkout", "-q", "--orphan", branch], cwd=dest)
        (dest / "results").mkdir(exist_ok=True)
        (dest / "results" / "README.md").write_text(
            "Checkpoints written every 10 minutes by nm_store.py. Finished runs are "
            "also copied to results/ on main.\n")
        _git_identity(dest)
        _run(["git", "add", "-A"], cwd=dest)
        _run(["git", "commit", "-q", "-m", f"start the {branch} branch"], cwd=dest)
        print(f"  [nm_store] {url} has no '{branch}' branch yet -- it is created on the first push")
    _git_identity(dest)
    return dest


def _find_in(clone_dir, name=None, prefix=None):
    res = Path(clone_dir) / "results"
    if not res.is_dir():
        return []
    if name:
        return [res / name] if (res / name).is_dir() else []
    return [d for d in res.iterdir() if d.is_dir() and d.name.startswith(prefix)]


def _archive(refresh=True):
    """fade's results branch (the Llama-2 paper stores), read-only."""
    try:
        return _clone(None, refresh=refresh, url=ARCHIVE_URL, dest=ARCHIVE_CLONE, branch="results")
    except Exception as e:
        print(f"  [nm_store] archive {ARCHIVE_URL} unavailable: {e}")
        return None


def restore_dir(name, dest, token, refresh=True) -> bool:
    """Copy results/<name> (an exact directory name) to dest: from the results
    branch of Detection-is-not-enough, else from fade's archive."""
    with _LOCK:
        hits = _find_in(_clone(token, refresh=refresh), name=name)
        where = REPO_URL
        if not hits and ARCHIVE_URL and ARCHIVE_URL != REPO_URL:
            a = _archive(refresh)
            hits = _find_in(a, name=name) if a else []
            where = ARCHIVE_URL
        if not hits:
            print(f"  [nm_store] results/{name} not found on {REPO_URL} or {ARCHIVE_URL}")
            return False
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(hits[0], dest)
    print(f"  [nm_store] restored results/{name} from {where} -> {dest} ({jsonl_lines(dest)} lines)")
    return True


def restore(run, dest, token, refresh=True, archive=False) -> int:
    """Restore the largest results/store_<run>_* checkpoint into dest, unless the
    local copy is already at least as large. Looks in Detection-is-not-enough only;
    archive=True also looks in fade's archive. It is OFF by default on purpose:
    fade holds a Sep-2026 'nm_qwen35_4b_v2_*' run made with the OLD code, and a new
    run must never silently resume from it. Returns the line count now in dest."""
    local = jsonl_lines(dest)
    with _LOCK:
        cands = [(jsonl_lines(d), d.name, d) for d in
                 _find_in(_clone(token, refresh=refresh), prefix=f"store_{run}_")]
        if not cands and archive and ARCHIVE_URL and ARCHIVE_URL != REPO_URL:
            a = _archive(refresh)
            cands = [(jsonl_lines(d), d.name, d) for d in
                     (_find_in(a, prefix=f"store_{run}_") if a else [])]
        cands.sort(reverse=True)
        if cands and cands[0][0] > local:
            shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(cands[0][2], dest)
            print(f"  [nm_store] {run}: restored {cands[0][1]} ({cands[0][0]} lines; local had {local})")
            return cands[0][0]
    print(f"  [nm_store] {run}: local {local} lines, "
          f"{'nothing larger on the branch' if cands else 'nothing on the branch'}")
    return local


def publish_main(src, name, token, message=None) -> bool:
    """[FIX 2026-12] Copy a FINISHED store to results/<name>/ on main (overwrites
    an older copy of the same run). Called once per run, never every 10 minutes."""
    if not token:
        print("  [nm_store] no GitHub token -- not publishing to main")
        return False
    with _LOCK:
        p = None
        for attempt in range(3):
            try:
                c = _clone(token, refresh=True, dest=MAIN_CLONE, branch=MAIN_BRANCH)
            except Exception as e:
                print(f"  [nm_store] clone of {MAIN_BRANCH} failed: {e}")
                return False
            d = c / "results" / name
            shutil.rmtree(d, ignore_errors=True)
            d.parent.mkdir(parents=True, exist_ok=True)
            _sanitise_copy(src, d)
            _run(["git", "add", "-A", "results"], cwd=c)
            if not _run(["git", "status", "--porcelain"], cwd=c).stdout.strip():
                print(f"  [nm_store] results/{name} on {MAIN_BRANCH} already up to date")
                return True
            _run(["git", "commit", "-q", "-m", message or f"results/{name}: finished run "
                  f"({jsonl_lines(d)} lines)"], cwd=c)
            p = _run(["git", "push", "origin", f"HEAD:{MAIN_BRANCH}"], cwd=c)
            if p.returncode == 0:
                break
    ok = p is not None and p.returncode == 0
    print(f"  [nm_store] publish results/{name} -> {MAIN_BRANCH}: "
          f"{'ok' if ok else '!! FAILED ' + _hide(p.stderr if p else '', token).strip()[:300]}")
    return ok


class Pusher:
    """Checkpoint a store to results/store_<run>_inprogress every `minutes`."""

    def __init__(self, store, run, token, minutes=10, verbose=True, publish=None, first_minutes=2):
        self.store, self.run, self.token = str(store), run, token
        self.publish = PUBLISH_MAIN if publish is None else publish
        self.interval = max(60, int(minutes * 60))
        # [FIX 2026-12b] the first save comes after 2 minutes, so a broken token or
        # repo shows up at once; a failed save is retried every 2 minutes, not 10
        self.first = max(30, int(first_minutes * 60))
        self.retry = 120
        self.verbose = verbose
        self._stop = threading.Event()
        self._thread = None
        self.last = 0
        self.fail_since = None
        self.snap = WORK / f"_nm_snap_{run}"

    def _log(self, m):
        if self.verbose:
            print(f"  [push {self.run}] {m}", flush=True)

    def push_now(self, final=False) -> bool:
        n = jsonl_lines(self.store)
        if n == 0 or (n <= self.last and not final):
            return False
        with _LOCK:
            dropped = _sanitise_copy(self.store, self.snap)
            n = jsonl_lines(self.snap)
            if n < self.last and not final:
                self._log(f"snapshot {n} < pushed {self.last}; refusing to shrink")
                return False
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            names = [f"store_{self.run}_inprogress"] + ([f"store_{self.run}_final_{stamp}"] if final else [])
            p = None
            for attempt in range(3):
                # refresh to the remote tip first: another notebook may have pushed
                try:
                    c = _clone(self.token, refresh=True)
                except Exception as e:
                    self._failed(f"clone failed: {_hide(str(e), self.token)}")
                    return False
                for nm in names:
                    d = c / "results" / nm
                    shutil.rmtree(d, ignore_errors=True)
                    shutil.copytree(self.snap, d)
                _run(["git", "add", "-A", "results"], cwd=c)
                _run(["git", "commit", "-m", f"{self.run} {stamp} ({n} lines)"], cwd=c)
                p = _run(["git", "push", "origin", f"HEAD:{BRANCH}"], cwd=c)
                if p.returncode == 0:
                    break
        if p is not None and p.returncode == 0:
            self.last = n
            self.fail_since = None
            STATUS[self.run] = (f"saved {n} lines at {datetime.datetime.now():%H:%M}"
                                + (" [FINAL]" if final else ""))
            self._log(f"pushed {n} lines" + (f" (dropped {dropped} torn)" if dropped else "")
                      + (" [FINAL]" if final else ""))
            if final and self.publish:
                publish_main(self.snap, self.run, self.token)
            return True
        self._failed(_hide(p.stderr if p else "", self.token).strip()[:300])
        return False

    def _failed(self, why):
        now = datetime.datetime.now()
        self.fail_since = self.fail_since or now
        mins = (now - self.fail_since).total_seconds() / 60
        STATUS[self.run] = f"!! SAVE FAILING for {mins:.0f} min: {why[:120]}"
        self._log(f"!! PUSH FAILED ({mins:.0f} min): {why}")
        if mins >= MAX_FAIL_MIN:
            self._log(f"!! GitHub saving has failed for {MAX_FAIL_MIN:.0f} minutes -- "
                      "stopping the GPU job so no more time is spent on a run that cannot resume")
            BROKEN.set()

    def _loop(self):
        wait = self.first
        while not self._stop.wait(wait):
            try:
                self.push_now()
            except Exception as e:
                self._failed(f"error {_hide(repr(e), self.token)}")
            wait = self.retry if self.fail_since else self.interval

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self._log(f"first save in {self.first // 60} min, then every {self.interval // 60} min "
                  f"-> {REPO_URL} branch '{BRANCH}', results/store_{self.run}_inprogress")
        STATUS.setdefault(self.run, "started, first save in a few minutes")
        return self

    def stop(self, final=True):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self.push_now(final=final)


def merge(shards, dest) -> Path:
    """Concatenate shard stores into dest. *.jsonl rows are de-duplicated by the
    keys above; *.json files come from the first shard, and any disagreement in a
    provenance file between shards is reported (it would mean the shards did not
    run the same system)."""
    shards = [Path(s) for s in shards if Path(s).is_dir()]
    if not shards:
        raise SystemExit("merge: no shard directories exist")
    dest = Path(dest)
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    names = sorted({f.name for s in shards for f in s.glob("*.jsonl")})
    for nm in names:
        keyf = DEDUP_KEYS.get(nm)
        seen, rows = set(), []
        for s in shards:
            f = s / nm
            if not f.exists():
                continue
            for ln in open(f, errors="replace"):
                if not ln.strip():
                    continue
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                k = keyf(d) if keyf else ln
                if k in seen:
                    continue
                seen.add(k)
                rows.append(d)
        if nm == "results.jsonl":
            rows.sort(key=lambda d: str(d.get("id")))
        with open(dest / nm, "w") as out:
            for d in rows:
                out.write(json.dumps(d) + "\n")
    for f in shards[0].iterdir():
        if f.is_file() and not f.name.endswith(".jsonl"):
            shutil.copy2(f, dest / f.name)
    for prov in ("mpv_provenance.json", "baselines_provenance.json"):
        blobs = []
        for s in shards:
            try:
                b = json.load(open(s / prov))
                blobs.append({k: b.get(k) for k in ("pool_size", "pool_fp", "seeds_fp", "model")})
            except Exception:
                pass
        if len({json.dumps(b, sort_keys=True) for b in blobs}) > 1:
            print(f"  !! [merge] {prov} differs between shards: {blobs}")
    (dest / "nm_merge.json").write_text(json.dumps(
        {"shards": [s.name for s in shards],
         "lines": {s.name: jsonl_lines(s) for s in shards}}, indent=2))
    print(f"  [merge] {len(shards)} shards -> {dest} ({jsonl_lines(dest)} lines)")
    return dest


def subset(src, dest, n) -> Path:
    """First n rows (by id) of a stage-3 store, and every jsonl row keyed to them."""
    src, dest = Path(src), Path(dest)
    rows = [json.loads(l) for l in open(src / "results.jsonl") if l.strip()]
    rows.sort(key=lambda d: d["id"])
    keep = {r["id"] for r in rows[:n]}
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    for f in src.iterdir():
        if f.suffix == ".jsonl":
            with open(dest / f.name, "w") as out:
                for ln in open(f):
                    if ln.strip() and json.loads(ln).get("id") in keep:
                        out.write(ln if ln.endswith("\n") else ln + "\n")
        elif f.is_file():
            shutil.copy2(f, dest / f.name)
    (dest / "nm_subset.json").write_text(json.dumps({"src": src.name, "n": len(keep)}))
    print(f"  [subset] {src.name}: first {len(keep)} rows -> {dest}")
    return dest


def push_dir(src, name, token, message=None) -> bool:
    """Copy any directory to results/<name> and push it (reports, figures)."""
    with _LOCK:
        c = _clone(token, refresh=True)
        d = c / "results" / name
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(src, d)
        _run(["git", "add", "-A", "results"], cwd=c)
        _run(["git", "commit", "-m", message or f"{name} {datetime.datetime.now():%Y%m%d_%H%M%S}"], cwd=c)
        p = _run(["git", "push", "origin", f"HEAD:{BRANCH}"], cwd=c)
    print(f"  [nm_store] push results/{name}: {'ok' if p.returncode == 0 else p.stderr.strip()[:160]}")
    return p.returncode == 0
