"""
nm_jobs.py -- every GPU job for the camera-ready, as lanes that run side by side.

A Kaggle T4x2 session has two GPUs. A 4B model in fp16 fits on one, so each
notebook runs TWO lanes in parallel (CUDA_VISIBLE_DEVICES=0 and =1). Llama-2-7B
needs both GPUs, so its notebook runs one lane over both.

    notebook        lanes                                                    starts
    --------------  -------------------------------------------------------  -----------------
    NB1 qwen        GPU0: train shard 0 -> [wait shard 1] -> prepare          now
                          (merge, CTC, budget, fidelity) -> held-out chain
                          -> GSM-Sym P1 shard 1 chain
                    GPU1: train shard 1 -> [wait prepare] -> P1 shard 0 chain
    NB2 llama       GPU0+1: GSM8K baselines (first N of the existing          now
                          stage-3 store) -> GSM-Sym P1 chain
    NB3 qwen test   GPU0: GSM8K test shard 0 chain                            when NB1 prints
                    GPU1: GSM8K test shard 1 chain                            PREPARE DONE
    NB4 score       CPU: merge shards, score_mpv, score_baselines, tables     when runs finish

A "chain" is: run_ctc_validate.py (pass-1 + detector + flagged cure, gold-free)
-> run_mpv.py (probes) -> run_baselines.py (resample + generic retry). Every step
resumes from its own output, and every store is checkpointed to the results branch
every 10 minutes, so a dead session costs at most 10 minutes: re-run the same
notebook and each lane restores and continues.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import nm_store as NS                                   # noqa: E402

WORK = NS.WORK
STORES = WORK / "stores"
LOGS = WORK / "nm_logs"
MARKS = WORK / "_nm_markers"

LLAMA = "meta-llama/Llama-2-7b-chat-hf"
# the exact directories the paper's Llama-2 numbers came from (verified by the
# pool fingerprint b44be787fea3 recorded in the stage-3 store's mpv_provenance.json)
LLAMA_POOL_DIR = "store_typed_train_audit2_d40_inprogress"
LLAMA_POOL_FP = "b44be787fea3"
LLAMA_CTC_DIR = "ctc2_audit2_latest"
LLAMA_TEST_DIR = "store_ctctest_audit2_a1_final_20260903_144740"
LLAMA_HELDOUT_DIR = "store_ctcval_train_audit2_a2_final_20260902_050134"


@dataclass
class Cfg:
    model: str = "Qwen/Qwen3.5-4B"
    dtype: str = "fp16"                 # from nm_smoke.py
    n_train: int = 500                  # GSM8K train, split over 2 shards
    n_heldout: int = 200                # GSM8K train, after the train slice (E1)
    n_test: int = 400                   # first N GSM8K test questions (paired with Llama-2)
    n_p1: int = 400                     # GSM-Symbolic P1, 4 instances x 100 templates
    p1_variant: str = "gsm_symbolic_p1"
    # Generation caps. Llama-2 ran at 400 (train) / 320 (eval) and rarely hit them.
    # Qwen3.5 writes 2-3x longer traces: at 400, 28% of its train traces hit the cap
    # and were right 13% of the time -- truncation, not reasoning. The rule we keep
    # across models is "the cap must not bind", so non-Llama models default to 1024.
    train_max_tok: int | None = None    # None -> 400 for Llama-2, 1024 otherwise
    eval_max_tok: int | None = None     # None -> 320 for Llama-2, 1024 otherwise
    # v1 = the 26 Sep Qwen run (3072-token prompt cut, 400 cap); v2 = the 27 Sep run
    # (old parser, repetition penalty 1.15; its stores are on fade). v3 = this code.
    run_version: str = "v3"
    n_probes: int = 1                   # the paper's results used ~1 probe per question
    # [FIX 2026-12] Qwen's model card asks for 1.0; Llama-2 ran at 1.15 (generation.py).
    repetition_penalty: float | None = 1.0      # None -> keep generation.py's 1.15
    pilot_n: int = 200                  # pilot checks after this many train pass-1 rows
    test_dataset: str = "gsm8k_platinum"  # the main Qwen test set (nm_data.load_test)
    # [FIX 2026-12b] pre-registered order: held-out BEFORE test. The held-out run
    # measures b, R, D; nm_breakeven.py predicts the test gain and fixes the test
    # threshold t* (prediction.json, pushed with the detector) before the test runs.
    heldout_first: bool = False
    flag_budget: float | None = None    # None -> nm_pick_budget.py decides (Qwen)
    llama_flag_budget: float = 0.40     # what Llama-2 stage 3 shipped
    gh_token: str | None = None
    hf_secret: str = "HF_TOKEN"
    push_minutes: int = 5               # [FIX 2026-12b] was 10

    def __post_init__(self):
        legacy = "llama-2" in self.model.lower()
        if self.train_max_tok is None:
            self.train_max_tok = 400 if legacy else 1024
        if self.eval_max_tok is None:
            self.eval_max_tok = 320 if legacy else 1024

    @property
    def tag(self) -> str:
        m = self.model.lower()
        if "qwen3.5" in m:
            base = "qwen35_" + m.split("-")[-1].replace(".", "")          # qwen35_4b
        else:
            base = "".join(c for c in m.split("/")[-1] if c.isalnum())[:16]
        return base if self.run_version in ("", "v1") else f"{base}_{self.run_version}"


# =============================================================================
# plumbing
# =============================================================================
def mark(name):
    MARKS.mkdir(parents=True, exist_ok=True)
    (MARKS / name).write_text(time.strftime("%H:%M:%S"))


def is_marked(name):
    return (MARKS / name).exists()


class Lane(threading.Thread):
    def __init__(self, name, gpus, steps, env=None):
        super().__init__(daemon=True)
        self.name_, self.gpus, self.steps = name, gpus, steps
        self.env = dict(os.environ)
        self.env["CUDA_VISIBLE_DEVICES"] = gpus
        self.env["PYTHONUNBUFFERED"] = "1"
        self.env.update(env or {})
        self.ok, self.error = True, None
        LOGS.mkdir(parents=True, exist_ok=True)
        self.log = open(LOGS / f"{name}.log", "a")

    def say(self, msg):
        line = f"[{self.name_} {time.strftime('%H:%M')}] {msg}"
        print(line, flush=True)
        self.log.write(line + "\n"); self.log.flush()

    def sh(self, cmd, env=None, quiet_prefixes=()):
        env_ = dict(self.env); env_.update(env or {})
        if NS.BROKEN.is_set():
            raise RuntimeError("GitHub saving is broken -- not starting " + cmd[:80])
        self.say(f"$ {cmd}")
        p = subprocess.Popen(cmd, shell=True, cwd=REPO, env=env_, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1,
                             start_new_session=True)

        def _watch():           # [FIX 2026-12b] stop the GPU job if saving is broken
            while p.poll() is None:
                if NS.BROKEN.wait(10):
                    self.say("!! GitHub saving broken -- stopping this job")
                    try:                    # the whole group: shell, python, and its children
                        os.killpg(p.pid, 15)
                    except Exception:
                        p.terminate()
                    return
        threading.Thread(target=_watch, daemon=True).start()
        for ln in p.stdout:
            ln = ln.rstrip()
            self.log.write(ln + "\n")
            if ln and not ln.startswith(quiet_prefixes):
                print(f"  {self.name_}| {ln}", flush=True)
        p.wait()
        self.log.flush()
        if p.returncode:
            raise RuntimeError(f"exit {p.returncode}: {cmd[:120]}")
        return p.returncode

    def run(self):
        t0 = time.time()
        for st in self.steps:
            try:
                st(self)
            except Exception as e:
                self.ok, self.error = False, repr(e)
                self.say(f"STOPPED on {getattr(st, '__name__', st)}: {e}")
                mark(f"FAILED_{self.name_}")      # so a lane waiting on this one stops too
                break
        self.say(f"lane finished ({'ok' if self.ok else 'FAILED'}) in {(time.time()-t0)/3600:.2f} h")


def run_lanes(lanes):
    for p in (MARKS.glob("FAILED_*") if MARKS.exists() else []):
        p.unlink()                                  # a re-run starts with a clean slate
    for ln in lanes:
        ln.start()
    for ln in lanes:
        ln.join()
    bad = [ln.name_ for ln in lanes if not ln.ok]
    print("\n" + "=" * 70)
    print("  ALL LANES OK" if not bad else f"  FAILED LANES: {bad} -- read {LOGS}/<lane>.log; "
          "re-running this cell resumes every step")
    print("=" * 70)
    return not bad


def step(fn):
    """Decorator so each step shows up by name in the lane log."""
    return fn


def need_token(cfg):
    """[FIX 2026-12b] GPU work never runs without GitHub saving (set NM_ALLOW_NO_GH=1
    to override for a local test)."""
    if not cfg.gh_token and os.environ.get("NM_ALLOW_NO_GH") != "1":
        raise RuntimeError("no GitHub token: refusing to run a GPU job that could not resume")


def with_push(run, store, cfg, body, publish=None):
    """Restore <run> from the branch, checkpoint it while `body` runs, push final.
    A store that already carries the _DONE marker is skipped (no model load).
    publish=False keeps a finished store off main (e.g. shards that get merged)."""
    def _s(lane):
        need_token(cfg)
        NS.restore(run, store, cfg.gh_token)
        if NS.is_done(store):
            lane.say(f"{run}: already finished (restored from GitHub) -- skipped")
            mark(run)
            return
        pu = (NS.Pusher(store, run, cfg.gh_token, cfg.push_minutes, publish=publish).start()
              if cfg.gh_token else None)
        ok = False
        try:
            body(lane)
            ok = True
            NS.mark_done(store, run=run)
        finally:
            if pu:
                # [FIX 2026-12] only a run that FINISHED is marked final (and copied
                # to main); a stopped or crashed run just saves its checkpoint
                saved = pu.stop(final=ok)
                lane.say(f"{run}: GitHub save {'ok' if saved or not ok else '!! FAILED'}"
                         f" -- {NS.STATUS.get(run, '')}")
                if ok and not saved:
                    raise RuntimeError(f"{run} finished but its final save to GitHub failed; "
                                       "re-run the cell to retry the save (nothing is regenerated)")
    _s.__name__ = f"run[{run}]"
    return _s


def wait_for(name, poll=30):
    def _s(lane):
        lane.say(f"waiting for {name} ...")
        while not is_marked(name):
            failed = [p.name for p in MARKS.glob("FAILED_*")] if MARKS.exists() else []
            if failed:
                raise RuntimeError(f"not waiting for {name}: {failed} failed -- fix and re-run the cell")
            time.sleep(poll)
        lane.say(f"{name} is done, continuing")
    _s.__name__ = f"wait[{name}]"
    return _s


def py(lane, script, args, env=None):
    launcher = os.environ.get("NM_LAUNCHER", "nm_patch.py")   # tests swap in a mock
    return lane.sh(f"python -u {launcher} {script} {args}", env=env)


# =============================================================================
# Qwen: train shards and prepare
# =============================================================================
def train_shard(cfg, k):
    run = f"nm_{cfg.tag}_train_s{k}"
    store = STORES / f"store_{run}"
    half = cfg.n_train // 2
    env = {"FADE_DTYPE": cfg.dtype}
    if cfg.repetition_penalty is not None:
        env["FADE_REPETITION_PENALTY"] = str(cfg.repetition_penalty)
    def body(lane):
        py(lane, "kaggle_run.py",
           f"--retry-mode typed+neg --negatives 2 --store-dir {store} --run-name {run} "
           f"--n-problems {half} --eval-offset {k * half} --model {cfg.model} --iterations 1 "
           f"--max-new-tokens {cfg.train_max_tok} --show-every 25 --secret-name {cfg.hf_secret}",
           env=env)
        mark(run)
    return with_push(run, store, cfg, body, publish=False)   # the MERGED store goes to main


def paths(cfg):
    return {"train": STORES / f"store_nm_{cfg.tag}_train",
            "ctc": STORES / f"nm_{cfg.tag}_ctc"}


def prepare(cfg):
    """CPU: merge the two train shards, train the detector, pick the budget,
    and run the executor-fidelity check. Pushes the merged store and the detector."""
    def _s(lane):
        need_token(cfg)
        P = paths(cfg)
        # [FIX 2026-12b] a new session: if prepare already finished, restore it and skip
        NS.restore(f"nm_{cfg.tag}_ctc", P["ctc"], cfg.gh_token)
        if NS.is_done(P["ctc"]) and (P["ctc"] / "ctc2.joblib").exists():
            NS.restore(f"nm_{cfg.tag}_train", P["train"], cfg.gh_token)
            mark(f"nm_{cfg.tag}_prepare")
            lane.say("prepare already finished (restored from GitHub) -- skipped")
            lane.say("PREPARE DONE -- the test notebook can start now")
            return
        shards = [STORES / f"store_nm_{cfg.tag}_train_s{k}" for k in (0, 1)]
        for k, d in enumerate(shards):
            if NS.jsonl_lines(d) == 0:
                NS.restore(f"nm_{cfg.tag}_train_s{k}", d, cfg.gh_token)
        NS.merge(shards, P["train"])
        P["ctc"].mkdir(parents=True, exist_ok=True)
        lane.sh(f"python -u ctc_data.py --stores {P['train']} --out {P['ctc']}/ctc_dataset.jsonl")
        lane.sh(f"python -u ctc_train2.py --data {P['ctc']}/ctc_dataset.jsonl --out-dir {P['ctc']}")
        lane.sh(f"python -u nm_pick_budget.py --ctc-report {P['ctc']}/ctc2_report.json "
                f"--train-store {P['train']} --out {P['ctc']}/budget.json")
        lane.sh(f"python -u mpv_offline_check.py --store {P['train']} --n-probes 2 "
                f"| tee {P['ctc']}/mpv_offline_check.txt")
        (P["ctc"] / "nm_cfg.json").write_text(json.dumps(
            {"model": cfg.model, "dtype": cfg.dtype, "n_train": cfg.n_train,
             "n_heldout": cfg.n_heldout, "n_test": cfg.n_test, "n_p1": cfg.n_p1,
             "p1_variant": cfg.p1_variant, "train_max_tok": cfg.train_max_tok,
             "eval_max_tok": cfg.eval_max_tok, "n_probes": cfg.n_probes,
             "run_version": cfg.run_version, "repetition_penalty": cfg.repetition_penalty,
             "test_dataset": cfg.test_dataset, "heldout_first": cfg.heldout_first}, indent=2))
        NS.mark_done(P["train"], run=f"nm_{cfg.tag}_train")
        NS.mark_done(P["ctc"], run=f"nm_{cfg.tag}_ctc")
        if cfg.gh_token:
            # train first: the ctc store's _DONE marker means "everything is saved"
            for d, nm in ((P["train"], f"nm_{cfg.tag}_train"), (P["ctc"], f"nm_{cfg.tag}_ctc")):
                if not NS.Pusher(d, nm, cfg.gh_token).push_now(final=True):
                    raise RuntimeError(f"prepare finished but saving {nm} to GitHub failed -- "
                                       "re-run the cell (prepare is CPU only and takes minutes)")
        mark(f"nm_{cfg.tag}_prepare")
        lane.say("PREPARE DONE -- the test notebook can start now")
    _s.__name__ = "prepare"
    return _s


def ensure_prepared(cfg):
    """For NB3: restore the merged train store and detector from the branch."""
    def _s(lane):
        P = paths(cfg)
        if not (P["ctc"] / "ctc2.joblib").exists():
            NS.restore(f"nm_{cfg.tag}_ctc", P["ctc"], cfg.gh_token)
        if NS.jsonl_lines(P["train"]) == 0:
            NS.restore(f"nm_{cfg.tag}_train", P["train"], cfg.gh_token)
        if not (P["ctc"] / "ctc2.joblib").exists() or not NS.is_done(P["ctc"]):
            raise RuntimeError("the train run has not finished on GitHub yet -- run the train "
                               "notebook until it prints PREPARE DONE, then this one")
        mark(f"nm_{cfg.tag}_prepare")
    _s.__name__ = "ensure_prepared"
    return _s


def budget_of(cfg):
    if cfg.flag_budget is not None:
        return cfg.flag_budget
    b = json.load(open(paths(cfg)["ctc"] / "budget.json"))
    return b["budget"]


# =============================================================================
# chains
# =============================================================================
def chain(cfg, run, *, model, pool, ctc, split, offset, n, dataset="gsm8k",
          budget=None, score=False, probes=True, baselines=True, use_prediction=False):
    store = STORES / f"store_{run}"
    max_tok = 320 if model == LLAMA else cfg.eval_max_tok
    env = {"FADE_DTYPE": cfg.dtype if model != LLAMA else "fp16",
           "FADE_TEST_DATASET": dataset}
    if model != LLAMA and cfg.repetition_penalty is not None:
        env["FADE_REPETITION_PENALTY"] = str(cfg.repetition_penalty)

    def body(lane):
        b = budget if budget is not None else budget_of(cfg)
        cut = f"--flag-budget {b}"
        if use_prediction:
            pr = paths(cfg)["ctc"] / "prediction.json"
            if not pr.exists():
                raise RuntimeError("no prediction.json: run the held-out notebook first "
                                   "(it fixes the test threshold before the test runs)")
            t = json.load(open(pr))["t_star"]
            cut = f"--threshold {t}"
            b = f"pre-registered t*={t:.3f}"
        lane.say(f"{run}: split={split} dataset={dataset} offset={offset} n={n} cut={b}")
        py(lane, "run_ctc_validate.py",
           f"--ctc {ctc} --pool-store {pool} --store-dir {store} --n-problems {n} "
           f"--split {split} --eval-offset {offset} {'' if score else '--no-score'} "
           f"{cut} --type-conf-gate 0.5 --retry-flagged --retrieval 3stage "
           f"--model {model} --max-new-tokens {max_tok} --show-every 25 "
           f"--secret-name {cfg.hf_secret}", env=env)
        if probes:
            py(lane, "run_mpv.py",
               f"--store {store} --pool-store {pool} --model {model} --n-probes {cfg.n_probes} "
               f"--max-new-tokens {max_tok} --secret-name {cfg.hf_secret}", env=env)
        if baselines:
            py(lane, "run_baselines.py",
               f"--store {store} --pool-store {pool} --model {model} --arms resample,generic "
               f"--max-new-tokens {max_tok} --secret-name {cfg.hf_secret}", env=env)
        mark(run)
    return with_push(run, store, cfg, body)


DNAME = {"gsm8k": "gsm8k", "gsm8k_platinum": "platinum", "gsm_plus": "plus"}


def dname_of(dataset):
    return DNAME.get(dataset, "p1")


def qwen_test_shard(cfg, k, dataset):
    P = paths(cfg)
    dname = dname_of(dataset)
    n = cfg.n_test if dname in ("gsm8k", "platinum", "plus") else cfg.n_p1
    half = n // 2
    return chain(cfg, f"nm_{cfg.tag}_test_{dname}_s{k}", model=cfg.model, pool=P["train"],
                 ctc=P["ctc"] / "ctc2.joblib", split="test", offset=k * half, n=half,
                 dataset=dataset, use_prediction=cfg.heldout_first)


def qwen_heldout(cfg):
    P = paths(cfg)
    return chain(cfg, f"nm_{cfg.tag}_heldout", model=cfg.model, pool=P["train"],
                 ctc=P["ctc"] / "ctc2.joblib", split="train", offset=cfg.n_train,
                 n=cfg.n_heldout, score=True, probes=False)


def redo_resample(cfg, run):
    """[FIX 2026-12b] Regenerate the resample baseline of a FINISHED store whose
    resample rows were written with pass-1's own seed (identical traces). Touches
    only stores marked _DONE, so it never races a notebook still writing one."""
    store = STORES / f"store_{run}"

    def _s(lane):
        need_token(cfg)
        NS.restore(run, store, cfg.gh_token)
        if not NS.is_done(store):
            lane.say(f"{run}: not finished on GitHub yet -- skipped (run this again later)")
            return
        bl = store / "baselines.jsonl"
        rows = [json.loads(l) for l in open(bl)] if bl.exists() else []
        res = [d for d in rows if d.get("arm") == "resample"]
        n_q = sum(1 for l in open(store / "results.jsonl") if l.strip())
        stale = [d for d in res if d.get("seed_scheme") != "per_arm_v2"]
        if not stale and len(res) >= n_q:
            lane.say(f"{run}: resample baseline already correct -- skipped")
            return
        lane.say(f"{run}: {len(stale)} old resample rows -> regenerating")
        pool = paths(cfg)["train"] if "llama" not in run else STORES / "llama2_pool"
        if NS.jsonl_lines(pool) == 0:
            NS.restore(f"nm_{cfg.tag}_train", pool, cfg.gh_token)
        model = cfg.model
        dataset = cfg.test_dataset if "_platinum" in run or "_gsm8k" in run or "_plus" in run \
            else (cfg.p1_variant if "_p1" in run else "gsm8k")
        env = {"FADE_DTYPE": cfg.dtype, "FADE_TEST_DATASET": dataset}
        if cfg.repetition_penalty is not None:
            env["FADE_REPETITION_PENALTY"] = str(cfg.repetition_penalty)
        pu = NS.Pusher(store, run, cfg.gh_token, cfg.push_minutes).start()
        ok = False
        try:
            py(lane, "run_baselines.py",
               f"--store {store} --pool-store {pool} --model {model} --arms resample "
               f"--max-new-tokens {cfg.eval_max_tok} --secret-name {cfg.hf_secret}", env=env)
            ok = True
        finally:
            saved = pu.stop(final=ok)
            lane.say(f"{run}: GitHub save {'ok' if saved else '!! FAILED'} -- {NS.STATUS.get(run, '')}")
            if ok and not saved:
                raise RuntimeError(f"{run}: final save failed; re-run the cell")
        heal_store(cfg, run)(lane)           # [FIX 2026-12c] keep rows other notebooks saved
    _s.__name__ = f"redo_resample[{run}]"
    return _s


def fix_resample_lanes(cfg):
    t = cfg.tag
    d = dname_of(cfg.test_dataset)
    return [Lane("gpu0", "0", [redo_resample(cfg, f"nm_{t}_test_{d}_s0"),
                               redo_resample(cfg, f"nm_{t}_test_p1_s0"),
                               redo_resample(cfg, f"nm_{t}_heldout")], {"FADE_DTYPE": cfg.dtype}),
            Lane("gpu1", "1", [redo_resample(cfg, f"nm_{t}_test_{d}_s1"),
                               redo_resample(cfg, f"nm_{t}_test_p1_s1")], {"FADE_DTYPE": cfg.dtype})]


def placebo_step(cfg, run, arms="typed_true,typed_random,told_wrong"):
    """[v2] Feedback placebo on a FINISHED test shard (run_placebo.py). Writes
    <store>/placebo.jsonl and saves it with the store; resumes per (id, arm)."""
    store = STORES / f"store_{run}"

    def _s(lane):
        need_token(cfg)
        NS.restore(run, store, cfg.gh_token)
        if not NS.is_done(store):
            lane.say(f"{run}: not finished on GitHub yet -- skipped (run this again later)")
            return
        pl = store / "placebo.jsonl"
        have = sum(1 for l in open(pl) if l.strip()) if pl.exists() else 0
        want = sum(1 for l in open(store / "results.jsonl") if l.strip()) * len(arms.split(","))
        if have >= want:
            lane.say(f"{run}: placebo already complete ({have} rows) -- skipped")
            return
        pool = paths(cfg)["train"]
        if NS.jsonl_lines(pool) == 0:
            NS.restore(f"nm_{cfg.tag}_train", pool, cfg.gh_token)
        dataset = cfg.p1_variant if "_p1" in run else cfg.test_dataset
        env = {"FADE_DTYPE": cfg.dtype, "FADE_TEST_DATASET": dataset}
        if cfg.repetition_penalty is not None:
            env["FADE_REPETITION_PENALTY"] = str(cfg.repetition_penalty)
        pu = NS.Pusher(store, run, cfg.gh_token, cfg.push_minutes).start()
        ok = False
        try:
            py(lane, "run_placebo.py",
               f"--store {store} --pool-store {pool} --model {cfg.model} --arms {arms} "
               f"--max-new-tokens {cfg.eval_max_tok} --secret-name {cfg.hf_secret}", env=env)
            ok = True
        finally:
            saved = pu.stop(final=ok)
            lane.say(f"{run}: GitHub save {'ok' if saved else '!! FAILED'} -- {NS.STATUS.get(run, '')}")
            if ok and not saved:
                raise RuntimeError(f"{run}: final save failed; re-run the cell")
        # another notebook may have saved this store meanwhile (the resample fix):
        # merge every snapshot so neither save replaces the other's rows
        heal_store(cfg, run)(lane)
        lane.say(f"{run}: PLACEBO DONE")
    _s.__name__ = f"placebo[{run}]"
    return _s


def heal_store(cfg, run):
    """[FIX 2026-12c] Rebuild one store from EVERY snapshot of it on the results
    branch. Two notebooks that wrote the same store at once (the resample fix and
    the placebo, run in parallel) each saved their own copy, and the later save
    replaced the other's rows on main. Here every *.jsonl is the union over all
    snapshots (keyed as in nm_store.DEDUP_KEYS); a resample row made with the fixed
    seed wins over an old one. Then the store is marked finished, saved and
    published to main again. CPU only, nothing is generated."""
    def _s(lane):
        need_token(cfg)
        with NS._LOCK:
            clone = NS._clone(cfg.gh_token, refresh=True)
            snaps = sorted(NS._find_in(clone, prefix=f"store_{run}_"),
                           key=lambda d: -NS.jsonl_lines(d))
        if not snaps:
            lane.say(f"{run}: nothing on GitHub -- skipped")
            return
        dest = STORES / f"store_{run}"
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(snaps[0], dest)
        names = sorted({f.name for d in snaps for f in d.glob("*.jsonl")})
        before = {nm: sum(1 for l in open(dest / nm) if l.strip()) if (dest / nm).exists() else 0
                  for nm in names}
        for nm in names:
            keyf = NS.DEDUP_KEYS.get(nm) or (lambda d: json.dumps(d, sort_keys=True))
            rows, order = {}, []
            for d in snaps:
                f = d / nm
                if not f.exists():
                    continue
                for ln in open(f, errors="replace"):
                    if not ln.strip():
                        continue
                    try:
                        r = json.loads(ln)
                    except Exception:
                        continue
                    k = keyf(r)
                    if k not in rows:
                        rows[k] = r; order.append(k)
                    elif (nm == "baselines.jsonl" and r.get("arm") == "resample"
                          and r.get("seed_scheme") == "per_arm_v2"
                          and rows[k].get("seed_scheme") != "per_arm_v2"):
                        rows[k] = r
            with open(dest / nm, "w") as out:
                for k in order:
                    out.write(json.dumps(rows[k]) + "\n")
        for d in snaps[1:]:                  # json files only one snapshot has
            for f in d.iterdir():
                if f.is_file() and not f.name.endswith(".jsonl") and not (dest / f.name).exists():
                    shutil.copy2(f, dest / f.name)
        after = {nm: sum(1 for l in open(dest / nm) if l.strip()) for nm in names}
        bl = [json.loads(l) for l in open(dest / "baselines.jsonl")] if (dest / "baselines.jsonl").exists() else []
        n_res = sum(1 for r in bl if r.get("arm") == "resample")
        lane.say(f"{run}: merged {len(snaps)} snapshots | " +
                 ", ".join(f"{nm} {before[nm]}->{after[nm]}" for nm in names if before[nm] != after[nm])
                 + f" | resample rows {n_res}")
        NS.mark_done(dest, healed_from=[d.name for d in snaps])
        if not NS.Pusher(dest, run, cfg.gh_token).push_now(final=True):
            raise RuntimeError(f"{run}: saving the merged store failed -- re-run the cell")
        lane.say(f"{run}: HEALED and saved")
    _s.__name__ = f"heal[{run}]"
    return _s


def heal_lanes(cfg):
    t, d = cfg.tag, dname_of(cfg.test_dataset)
    runs = [f"nm_{t}_test_{d}_s0", f"nm_{t}_test_{d}_s1", f"nm_{t}_test_p1_s0",
            f"nm_{t}_test_p1_s1", f"nm_{t}_heldout"]
    return [Lane("cpu", "", [heal_store(cfg, r) for r in runs], {})]


def placebo_lanes(cfg, which="test"):
    """[v2] One test shard per T4. which: "test" (the model's main test set) or "p1"."""
    d = "p1" if which == "p1" else dname_of(cfg.test_dataset)
    return [Lane(f"gpu{k}", str(k), [placebo_step(cfg, f"nm_{cfg.tag}_test_{d}_s{k}")],
                 {"FADE_DTYPE": cfg.dtype}) for k in (0, 1)]


def v2_cells(cfg):
    """[v2] Restore + merge this model's finished stores and export gold. Returns
    nm_v2.py --cell specs. CPU only."""
    g = cfg.gh_token
    STORES.mkdir(parents=True, exist_ok=True)
    mname = cfg.model.split("/")[-1]
    specs = []

    def merged(name):
        shards = []
        for k in range(2):
            d = STORES / f"store_{name}_s{k}"
            NS.restore(f"{name}_s{k}", d, g)
            if (d / "results.jsonl").exists():
                if not NS.is_done(d):
                    print(f"  -- {name}_s{k}: still running on GitHub; using what is saved so far")
                shards.append(d)
        dest = STORES / f"store_{name}"
        if shards:
            NS.merge(shards, dest)
        return dest
    tds = getattr(cfg, "test_dataset", "gsm8k")
    tname = {"gsm8k": "GSM8K", "gsm8k_platinum": "GSM8K-Platinum", "gsm_plus": "GSM-Plus"}.get(tds, tds)
    test_gold = STORES / f"{tds}_gold.jsonl"
    p1_gold = STORES / f"{cfg.p1_variant}_gold.jsonl"
    if not test_gold.exists():
        stream(f"python -u nm_data.py --test-set {tds} --n {cfg.n_test} --export {test_gold}")
    if not p1_gold.exists():
        stream(f"python -u nm_data.py --variant {cfg.p1_variant} --n {cfg.n_p1} --export {p1_gold}")
    ho = STORES / f"store_nm_{cfg.tag}_heldout"
    NS.restore(f"nm_{cfg.tag}_heldout", ho, g)
    q_test = merged(f"nm_{cfg.tag}_test_{dname_of(tds)}")
    q_p1 = merged(f"nm_{cfg.tag}_test_p1")
    if (q_test / "results.jsonl").exists():
        specs.append(f"{mname} {tname}={q_test},{test_gold}," + (str(ho) if (ho / "results.jsonl").exists() else ""))
    if (q_p1 / "results.jsonl").exists():
        specs.append(f"{mname} GSM-Sym P1={q_p1},{p1_gold},")
    return specs


def v2_analysis(cfgs, out="nm_reports/v2"):
    """[v2] Analyses 1, 2, 3, 5 (and 4 where placebo.jsonl exists) over every
    model's cells -> WORK/out/v2_report.md + .json. CPU only."""
    specs = []
    for c in cfgs:
        specs += v2_cells(c)
    if not specs:
        raise SystemExit("no finished test store found on GitHub")
    dest = WORK / out
    args = " ".join(f'--cell "{s}"' for s in specs)
    rc = stream(f"python -u nm_v2.py --out {dest} {args}")
    if rc:
        raise RuntimeError(f"nm_v2.py exited {rc}")
    return dest


def predict_step(cfg):
    """[FIX 2026-12b] After the held-out run: predict the test gain and fix t*.
    Pushed with the detector BEFORE any test row exists (heldout_first)."""
    def _s(lane):
        need_token(cfg)
        P = paths(cfg)
        ho = STORES / f"store_nm_{cfg.tag}_heldout"
        if NS.jsonl_lines(ho) == 0:
            NS.restore(f"nm_{cfg.tag}_heldout", ho, cfg.gh_token)
        if (P["ctc"] / "prediction.json").exists():
            lane.say("prediction.json already exists -- kept (a prediction is made once)")
            return
        shipped = "" if cfg.heldout_first else \
            f"--shipped-threshold {json.load(open(P['ctc'] / 'budget.json'))['threshold']}"
        lane.sh(f"python -u nm_breakeven.py predict --heldout {ho} --n-test {cfg.n_test} "
                f"{shipped} --out {P['ctc']}/prediction.json")
        if not NS.Pusher(P["ctc"], f"nm_{cfg.tag}_ctc", cfg.gh_token).push_now(final=True):
            raise RuntimeError("saving prediction.json to GitHub failed -- re-run the cell")
        mark(f"nm_{cfg.tag}_prediction")
        lane.say("PREDICTION SAVED -- the test notebook can start now")
    _s.__name__ = "predict"
    return _s


def ensure_prediction(cfg):
    def _s(lane):
        P = paths(cfg)
        if not (P["ctc"] / "prediction.json").exists():
            NS.restore(f"nm_{cfg.tag}_ctc", P["ctc"], cfg.gh_token)
        if not (P["ctc"] / "prediction.json").exists():
            raise RuntimeError("this model runs held-out FIRST: run its held-out notebook "
                               "(fade_qwen2b_heldout_kaggle) until it prints PREDICTION SAVED, then this one")
        mark(f"nm_{cfg.tag}_prediction")
    _s.__name__ = "ensure_prediction"
    return _s


# =============================================================================
# Llama-2
# =============================================================================
def llama_assets(cfg):
    def _s(lane):
        pool, ctc = STORES / "llama2_pool", STORES / "llama2_ctc"
        if not pool.exists():
            NS.restore_dir(LLAMA_POOL_DIR, pool, cfg.gh_token)
        if not ctc.exists():
            NS.restore_dir(LLAMA_CTC_DIR, ctc, cfg.gh_token)
        from classification import TraceStore
        import hashlib
        ex = TraceStore(root=pool).exemplars()
        fp = hashlib.sha1("␟".join(sorted(str(e.get("question", "")) for e in ex))
                          .encode()).hexdigest()[:12]
        if fp != LLAMA_POOL_FP:
            raise RuntimeError(f"Llama-2 pool fingerprint {fp} != {LLAMA_POOL_FP}")
        lane.say(f"Llama-2 pool {len(ex)} exemplars, fingerprint {fp} matches stage 3")
    _s.__name__ = "llama_assets"
    return _s


def llama_gsm8k_baselines(cfg):
    run = "nm_llama2_test_gsm8k"
    store = STORES / f"store_{run}"
    pool = STORES / "llama2_pool"

    def body(lane):
        if NS.jsonl_lines(store) == 0 or not (store / "results.jsonl").exists():
            tmp = STORES / "_llama_stage3_full"
            NS.restore_dir(LLAMA_TEST_DIR, tmp, cfg.gh_token)
            NS.subset(tmp, store, cfg.n_test)
        py(lane, "run_baselines.py",
           f"--store {store} --pool-store {pool} --model {LLAMA} --arms resample,generic "
           f"--max-new-tokens 320 --secret-name {cfg.hf_secret}")
        mark(run)
    return with_push(run, store, cfg, body)


def llama_p1(cfg):
    return chain(cfg, "nm_llama2_test_p1", model=LLAMA, pool=STORES / "llama2_pool",
                 ctc=STORES / "llama2_ctc" / "ctc2.joblib", split="test", offset=0,
                 n=cfg.n_p1, dataset=cfg.p1_variant, budget=cfg.llama_flag_budget)


# =============================================================================
# the notebooks
# =============================================================================
def nb1_lanes(cfg):
    env = {"FADE_DTYPE": cfg.dtype}
    if cfg.dtype == "fp32":          # the model needs both GPUs: one lane, same steps in order
        return [Lane("gpu01", "0,1", [train_shard(cfg, 0), train_shard(cfg, 1), prepare(cfg),
                                      qwen_heldout(cfg), qwen_test_shard(cfg, 0, cfg.p1_variant),
                                      qwen_test_shard(cfg, 1, cfg.p1_variant)], env)]
    lane0 = Lane("gpu0", "0", [train_shard(cfg, 0), wait_for(f"nm_{cfg.tag}_train_s1"),
                               prepare(cfg), qwen_heldout(cfg),
                               qwen_test_shard(cfg, 1, cfg.p1_variant)], env)
    lane1 = Lane("gpu1", "1", [train_shard(cfg, 1), wait_for(f"nm_{cfg.tag}_prepare"),
                               qwen_test_shard(cfg, 0, cfg.p1_variant)], env)
    return [lane0, lane1]


def nb2_lanes(cfg):
    return [Lane("llama", "0,1", [llama_assets(cfg), llama_gsm8k_baselines(cfg), llama_p1(cfg)])]


def nb3_lanes(cfg):
    env = {"FADE_DTYPE": cfg.dtype}
    if cfg.dtype == "fp32":
        return [Lane("gpu01", "0,1", [ensure_prepared(cfg), qwen_test_shard(cfg, 0, "gsm8k"),
                                      qwen_test_shard(cfg, 1, "gsm8k")], env)]
    first = [ensure_prepared(cfg)] + ([ensure_prediction(cfg)] if cfg.heldout_first else [])
    gate = f"nm_{cfg.tag}_prediction" if cfg.heldout_first else f"nm_{cfg.tag}_prepare"
    return [Lane("gpu0", "0", first + [qwen_test_shard(cfg, 0, cfg.test_dataset)], env),
            Lane("gpu1", "1", [wait_for(gate), qwen_test_shard(cfg, 1, cfg.test_dataset)], env)]


def nb3b_lanes(cfg, with_p1=True, with_llama_p1=False):
    """[FIX 2026-12] the second GPU session after the main test: the held-out
    calibration run (GPU 0) and GSM-Symbolic P1 (GPU 1). Llama-2 on P1 needs both
    GPUs, so it is a separate, optional session."""
    env = {"FADE_DTYPE": cfg.dtype}
    lanes = [Lane("gpu0", "0", [ensure_prepared(cfg), qwen_heldout(cfg), predict_step(cfg)], env)]
    if with_p1:
        lanes.append(Lane("gpu1", "1", [wait_for(f"nm_{cfg.tag}_prepare"),
                                        qwen_test_shard(cfg, 0, cfg.p1_variant),
                                        qwen_test_shard(cfg, 1, cfg.p1_variant)], env))
    return lanes


def cfg_from_branch(gh_token, model_hint="Qwen/Qwen3.5-4B", **overrides):
    """For NB3/NB4: rebuild the Cfg NB1 actually used (model, dtype, sizes) from the
    nm_cfg.json that prepare() pushed next to the detector."""
    import dataclasses
    tag = Cfg(model=model_hint).tag
    d = STORES / f"nm_{tag}_ctc"
    STORES.mkdir(parents=True, exist_ok=True)
    if not (d / "nm_cfg.json").exists():
        NS.restore(f"nm_{tag}_ctc", d, gh_token)
    if not (d / "nm_cfg.json").exists() or not NS.is_done(d):
        raise SystemExit(f"the {model_hint} train run has not finished on GitHub yet -- run "
                         "its train notebook until it prints PREPARE DONE, then this notebook")
    blob = json.load(open(d / "nm_cfg.json"))
    fields = {f.name for f in dataclasses.fields(Cfg)}
    blob = {k: v for k, v in blob.items() if k in fields}
    blob.update(overrides)
    cfg = Cfg(gh_token=gh_token, **blob)
    print(f"  config from NB1: {blob}")
    return cfg


def stream(cmd, env=None):
    """Run a shell command from the notebook and stream its output into the cell."""
    env_ = dict(os.environ); env_.update(env or {})
    p = subprocess.Popen(cmd, shell=True, cwd=REPO, env=env_, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    for ln in p.stdout:
        print(ln, end="", flush=True)
    return p.wait()


def pick_model(candidates=(("Qwen/Qwen3.5-4B", "fp16"), ("Qwen/Qwen3.5-4B", "fp32"),
                           ("Qwen/Qwen3-4B-Instruct-2507", "fp16")), n=12):
    """Smoke-test candidates in order; return the first (model, dtype) that passes."""
    for m, d in candidates:
        print("\n" + "#" * 70 + f"\n#  SMOKE TEST  {m}  {d}\n" + "#" * 70, flush=True)
        rc = stream(f"python -u nm_patch.py nm_smoke.py --model {m} --n {n} "
                    f"--out {WORK}/nm_smoke_{d}.json",
                    env={"CUDA_VISIBLE_DEVICES": "0" if d != "fp32" else "0,1", "FADE_DTYPE": d})
        if rc == 0:
            print(f"\n  -> using {m} in {d}")
            return m, d
        print(f"\n  {m} {d} failed (exit {rc}); trying the next candidate")
    raise SystemExit("no candidate passed the smoke test -- read the output above")


# =============================================================================
# scoring (CPU)
# =============================================================================
def score_all(cfg, out="nm_reports", with_llama=True):
    """Restore every store, merge shards, score, and build the tables."""
    class _L:                      # a minimal lane for shell output
        name_ = "score"
        def sh(self, cmd, env=None):
            env_ = dict(os.environ); env_.update(env or {})
            print(f"$ {cmd}", flush=True)
            r = subprocess.run(cmd, shell=True, cwd=REPO, env=env_)
            if r.returncode:
                print(f"  !! exit {r.returncode}")
            return r.returncode
    L = _L()
    g = cfg.gh_token
    P = paths(cfg)
    STORES.mkdir(parents=True, exist_ok=True)
    NS.restore(f"nm_{cfg.tag}_ctc", P["ctc"], g)
    runs = []

    def merged(name, n_shards=2):
        shards = []
        for k in range(n_shards):
            d = STORES / f"store_{name}_s{k}"
            NS.restore(f"{name}_s{k}", d, g)
            if (d / "results.jsonl").exists():
                shards.append(d)
        dest = STORES / f"store_{name}"
        if not shards:                         # [FIX 2026-12] not run yet -> skipped below
            return dest
        NS.merge(shards, dest)
        return dest

    # gold files, written once. [FIX 2026-12] every non-GSM8K set is scored from its
    # OWN gold (Platinum revised some answers), never from GSM8K test.
    p1_gold = STORES / f"{cfg.p1_variant}_gold.jsonl"
    L.sh(f"python -u nm_data.py --variant {cfg.p1_variant} --n {cfg.n_p1} --export {p1_gold}")
    tds = getattr(cfg, "test_dataset", "gsm8k")
    test_gold = None
    if tds != "gsm8k":
        test_gold = STORES / f"{tds}_gold.jsonl"
        L.sh(f"python -u nm_data.py --test-set {tds} --n {cfg.n_test} --export {test_gold}")
    tname = {"gsm8k": "GSM8K", "gsm8k_platinum": "GSM8K-Platinum", "gsm_plus": "GSM-Plus"}.get(tds, tds)

    q_test = merged(f"nm_{cfg.tag}_test_{dname_of(tds)}")
    q_p1 = merged(f"nm_{cfg.tag}_test_p1")
    q_ho = STORES / f"store_nm_{cfg.tag}_heldout"
    NS.restore(f"nm_{cfg.tag}_heldout", q_ho, g)
    ctc_q = P["ctc"] / "ctc2.joblib"
    mname = cfg.model.split('/')[-1]
    jobs = [(f"{mname}|{tname}", q_test, ctc_q,
             f"--split test --gold-jsonl {test_gold}" if test_gold else "--split test",
             q_ho, "none", {"FADE_TEST_DATASET": tds}),
            (f"{mname}|GSM-Sym P1", q_p1, ctc_q,
             f"--split test --gold-jsonl {p1_gold}", None, "template",
             {"FADE_TEST_DATASET": cfg.p1_variant})]
    if with_llama:
        l_test = STORES / "store_nm_llama2_test_gsm8k"
        l_p1 = STORES / "store_nm_llama2_test_p1"
        l_ho = STORES / "llama2_heldout"
        # Llama-2 comparison stores: the ones re-run with this code if they exist,
        # otherwise the Sep-2026 ones archived on fade (archive=True)
        NS.restore("nm_llama2_test_gsm8k", l_test, g, archive=True)
        NS.restore("nm_llama2_test_p1", l_p1, g, archive=True)
        if not l_ho.exists():
            NS.restore_dir(LLAMA_HELDOUT_DIR, l_ho, g)
        if not (STORES / "llama2_ctc").exists():
            NS.restore_dir(LLAMA_CTC_DIR, STORES / "llama2_ctc", g)
        ctc_l = STORES / "llama2_ctc" / "ctc2.joblib"
        jobs = [("Llama-2-7B|GSM8K", l_test, ctc_l, "--split test", l_ho, "none",
                 {"FADE_TEST_DATASET": "gsm8k"}),
                ("Llama-2-7B|GSM-Sym P1", l_p1, ctc_l, f"--split test --gold-jsonl {p1_gold}",
                 None, "template", {"FADE_TEST_DATASET": cfg.p1_variant})] + jobs
    for label, store, ctc, split_args, ho, cl, jenv in jobs:
        if not (store / "results.jsonl").exists():
            print(f"  -- {label}: no store yet, skipped")
            continue
        launcher = os.environ.get("NM_LAUNCHER", "nm_patch.py")
        L.sh(f"python -u {launcher} score_mpv.py --store {store} --ctc {ctc} {split_args}", env=jenv)
        L.sh(f"python -u {launcher} score_baselines.py --store {store} {split_args} --label '{label}' "
             f"--cluster {cl}" + (f" --heldout-store {ho}" if ho and ho.exists() else ""), env=jenv)
        if (store / "baselines_report.json").exists():
            runs.append(f'--run "{label}={store}"')
    if runs:
        L.sh(f"python -u nm_tables.py --out {WORK / out} " + " ".join(runs))
    # [FIX 2026-12b] the break-even rule as a prediction: held-out -> test, per cell
    (WORK / out).mkdir(parents=True, exist_ok=True)
    pred = P["ctc"] / "prediction.json"
    if not pred.exists() and (q_ho / "results.jsonl").exists() and (P["ctc"] / "budget.json").exists():
        # a run that did not pre-register (the 4B): predict from its held-out run at
        # the threshold its test actually used -- still held-out data only
        L.sh(f"python -u nm_breakeven.py predict --heldout {q_ho} --n-test {cfg.n_test} "
             f"--shipped-threshold {json.load(open(P['ctc'] / 'budget.json'))['threshold']} "
             f"--out {pred}")
    gold_arg = f"--gold-jsonl {test_gold}" if test_gold else ""
    if pred.exists() and (q_test / "results.jsonl").exists():
        L.sh(f"python -u nm_breakeven.py check --prediction {pred} --test {q_test} {gold_arg} "
             f"--label '{mname}|{tname}' --out {WORK / out}/breakeven_{cfg.tag}.json",
             env={"FADE_TEST_DATASET": tds})
    elif not pred.exists():
        print(f"  -- break-even check for {mname}: no prediction.json yet (run the held-out notebook)")
    if with_llama and (l_test / "results.jsonl").exists() and (l_ho / "results.jsonl").exists():
        thr = json.loads(open(l_test / "results.jsonl").readline()).get("threshold")
        L.sh(f"python -u nm_breakeven.py predict --heldout {l_ho} --n-test "
             f"{sum(1 for _ in open(l_test / 'results.jsonl'))} --shipped-threshold {thr} "
             f"--out {STORES}/llama2_prediction.json")
        L.sh(f"python -u nm_breakeven.py check --prediction {STORES}/llama2_prediction.json "
             f"--test {l_test} --label 'Llama-2-7B|GSM8K' --out {WORK / out}/breakeven_llama2.json",
             env={"FADE_TEST_DATASET": "gsm8k"})
    return WORK / out


def breakeven_cells(report_dirs, out):
    """One table over every cell's break-even check (P1..P4)."""
    reps = sorted({str(p) for d in report_dirs for p in Path(d).glob("breakeven_*.json")})
    if not reps:
        print("  no break-even checks yet")
        return None
    out = Path(out)
    subprocess.run(f"python -u nm_breakeven.py cells --reports {' '.join(reps)} --out {out}",
                   shell=True, cwd=REPO)
    return out
