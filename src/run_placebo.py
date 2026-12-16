"""
run_placebo.py -- the feedback placebo (paper v2, experiment 4). GPU.

Why does the typed retry break so many correct answers? Three new retries of
EVERY question of a finished store separate the possible causes:

    arm           what the retry is given                                 tests
    ------------  ------------------------------------------------------  --------------------
    typed_true    the shipped cure, exactly (apply_cure, the detector's    replicates shipped on
                  predicted type, same gate, negatives, prefill)           every question
    typed_random  the same cure for a RANDOM other failure type            does the CONTENT of
                  (seeded per question)                                    the diagnosis matter?
    told_wrong    the generic arm's exemplars + one sentence: "A previous  is it the PRESSURE of
                  attempt at this question got the wrong answer."          being told it failed?
                  no type, no prefill, greedy

The generic retry (no instruction) already exists in baselines.jsonl, so the
four together give: generic -> told_wrong (pressure) -> typed_random (a typed
cure) -> typed_true (the right typed cure).

Flagged rows already hold the shipped retry; typed_true copies it instead of
regenerating (same code path, greedy), so it costs nothing there.

USAGE
    python nm_patch.py run_placebo.py --store <finished test store> --pool-store <train store> \\
        --model Qwen/Qwen3.5-4B --arms typed_true,typed_random,told_wrong
RESUME   keyed by (id, arm) in <store>/placebo.jsonl. Gold is never opened.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import generation as G
import kaggle_run as K
from extraction import extract_final_answer

ARMS = ("typed_true", "typed_random", "told_wrong")
TYPES = ("AL", "WP", "SM", "CE")
TOLD_WRONG = ("A previous attempt at this question got the wrong answer. "
              "Solve it again carefully.")


def random_type(rid, avoid):
    choices = [t for t in TYPES if t != avoid]
    return choices[zlib.crc32(f"placebo|{rid}".encode()) % len(choices)]


def main():
    ap = argparse.ArgumentParser(description="feedback placebo over a finished store")
    ap.add_argument("--store", required=True)
    ap.add_argument("--pool-store", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--exemplar-budget", type=int, default=8)
    ap.add_argument("--retrieval", default="3stage")
    ap.add_argument("--seed-pool", type=int, default=2000)
    ap.add_argument("--strategy", type=int, default=2)
    ap.add_argument("--type-conf-gate", type=float, default=0.5)
    ap.add_argument("--n-neg", type=int, default=2)
    ap.add_argument("--out", default=None, help="default <store>/placebo.jsonl")
    ap.add_argument("--secret-name", default="HF_TOKEN")
    ap.add_argument("--show-every", type=int, default=25)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    bad = [x for x in arms if x not in ARMS]
    if bad:
        raise SystemExit(f"unknown arm(s) {bad}; choose from {ARMS}")
    root = Path(a.store)
    rows = [json.loads(l) for l in open(root / "results.jsonl") if l.strip()]
    rows.sort(key=lambda r: r["id"])
    if a.limit:
        rows = rows[:a.limit]
    leak = [k for r in rows for k in ("gold_answer", "correct") if k in r]
    if leak:
        raise SystemExit("this store carries gold -- run the placebo on a gold-free test store")
    out_path = Path(a.out) if a.out else root / "placebo.jsonl"
    done = set()
    if out_path.exists():
        for ln in open(out_path):
            try:
                d = json.loads(ln); done.add((d["id"], d["arm"]))
            except Exception:
                pass
    todo = [(r, arm) for r in rows for arm in arms if (r["id"], arm) not in done]
    n_copy = sum(1 for r, arm in todo if arm == "typed_true" and r.get("retry_trace"))
    print("=" * 74)
    print(f"  PLACEBO over {len(rows)} rows of {root.name} | arms {arms}")
    print(f"  done {len(done)} | to do {len(todo)} ({n_copy} copied from the shipped retry, "
          f"{len(todo) - n_copy} to generate)")
    print("=" * 74)
    if a.dry_run or not todo:
        return

    from classification import TraceStore
    pool = TraceStore(root=Path(a.pool_store)).exemplars()
    for r in pool:
        assert "gold_solution" not in r and "gold_answer" not in r, "GOLD LEAK in pool"
    K.MODEL_ID = a.model
    G.set_exemplar_budget(a.exemplar_budget)
    neg = None
    if a.n_neg > 0:
        try:
            from negatives import NegativeBank
            neg = NegativeBank.from_store(Path(a.pool_store))
        except Exception as e:
            print(f"  negatives unavailable ({e}); typed arms run without them")
    token = K.resolve_hf_token(a.secret_name)
    train = K._load_split("train", a.seed_pool)
    manual, _ = K.build_seeds_and_eval_order(train, a.seed_pool)
    seeds = manual.get(a.strategy, [])
    model, tok = K.load_model(token)
    gen = G.ExemplarGenerator(model=model, tokenizer=tok)
    import torch

    (root / "placebo_provenance.json").write_text(json.dumps(
        {"model": a.model, "arms": arms, "max_new_tokens": a.max_new_tokens,
         "type_conf_gate": a.type_conf_gate, "n_neg": a.n_neg, "negatives": neg is not None,
         "told_wrong_instruction": TOLD_WRONG, "pool_size": len(pool), "n_seeds": len(seeds)},
        indent=2))

    f = open(out_path, "a")
    t0 = time.time(); n_gen = 0
    for i, (r, arm) in enumerate(todo, 1):
        q = r["question"]
        prev = r.get("trace") or ""
        prev_ans = r.get("final_answer")
        if prev_ans is None:
            prev_ans = extract_final_answer(prev)
        gated = float(r.get("type_confidence") or 0.0) < a.type_conf_gate
        rec = {"id": r["id"], "arm": arm, "question": q, "flagged": bool(r.get("flagged"))}
        torch.manual_seed(zlib.crc32(f"placebo|{r['id']}|{arm}".encode()) & 0x7FFFFFFF)
        ts = time.time()
        if arm == "typed_true" and r.get("retry_trace"):
            trace = r["retry_trace"]
            rec.update(copied_from_shipped=True, cure_type=r.get("cure_type"),
                       mode=r.get("cure_mode"))
        elif arm in ("typed_true", "typed_random"):
            if arm == "typed_true":
                use_type = None if gated else r.get("predicted_type")
            else:
                use_type = random_type(r["id"], r.get("predicted_type"))
            mode = "generic" if use_type is None else ("typed+neg" if neg else "typed")
            trace, meta = K.apply_cure(gen, q, prev, prev_ans, use_type, pool, seeds,
                                       a.max_new_tokens, mode=mode, budget=a.exemplar_budget,
                                       negatives=neg, n_neg=a.n_neg, rec_id=r["id"])
            rec.update(cure_type=meta.get("cure_type"), mode=mode, gated=gated,
                       prefill=meta.get("prefill", ""),
                       instruction=meta.get("instruction_sent", ""),
                       symbolic_repair=bool(meta.get("symbolic_repair") or meta.get("symbolic_repair_post")))
            n_gen += 1
        else:                                   # told_wrong
            positives = K.select_generic_positives(pool, seeds, a.exemplar_budget, question=q)
            prompt, extra = K.build_retry_prompt(q, positives, TOLD_WRONG)
            traces, _ = gen._run_model(prompt, temperature=0.0, max_new_tokens=a.max_new_tokens,
                                       num_return_sequences=1, return_logprobs=False,
                                       extra_system=extra, problem=q)
            trace = traces[0]
            rec.update(mode="told_wrong", instruction=TOLD_WRONG)
            n_gen += 1
        rec.update(trace=trace, answer=extract_final_answer(trace), sec=round(time.time() - ts, 2))
        f.write(json.dumps(rec) + "\n"); f.flush()
        if a.show_every and n_gen and (n_gen % a.show_every == 0) and not rec.get("copied_from_shipped"):
            el = time.time() - t0
            left = (len(todo) - i) * el / max(i, 1)
            print(f"  [{i}/{len(todo)}] {el / n_gen:.1f}s/gen | ~{left / 3600:.1f} h left", flush=True)
    f.close()
    print(f"\n  done: {n_gen} generations in {(time.time() - t0) / 3600:.2f} h -> {out_path}")
    print("  gold was never opened. Score it with the v2 analysis notebook (nm_v2.py).")


if __name__ == "__main__":
    main()
