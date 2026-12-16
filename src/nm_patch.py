"""
nm_patch.py -- run the UNCHANGED FADE pipeline on a newer model and a second dataset.

Nothing in the existing scripts is edited. This module patches three functions of
kaggle_run at import time and then runs the requested script, so every stage
(kaggle_run.py, run_ctc_validate.py, run_mpv.py, score_mpv.py, ...) sees the same
patched loader:

    python nm_patch.py kaggle_run.py        --model Qwen/Qwen3.5-4B ...
    python nm_patch.py run_ctc_validate.py  --model Qwen/Qwen3.5-4B ...
    FADE_TEST_DATASET=gsm_symbolic_p1 python nm_patch.py run_ctc_validate.py --split test ...

WHAT IS PATCHED, AND WHY
------------------------
1. kaggle_run.load_model  (only for models that are NOT Llama-2; Llama-2 goes
   through the original function byte-for-byte)
     - chat mode is FORCED on. autodetect_chat_mode() looks for 'chat',
       'instruct' or '-it' in the id, and 'Qwen/Qwen3.5-4B' has none of them, so
       the original would have sent raw completion text to a chat model.
     - thinking is OFF. Qwen3.5 thinks by default; every apply_chat_template call
       gets enable_thinking=False, so traces are ordinary chain-of-thought the
       equation extractor can read, comparable to Llama-2's.
     - dtype from FADE_DTYPE (fp16 default; T4 has no bf16). nm_smoke.py decides.
     - sampling defaults normalised to what Llama-2 ran with. generation.py sets
       temperature, top_p and repetition_penalty explicitly on every call; the one
       thing a model's own generation_config can still inject is top_k / min_p.
       Qwen ships top_k=20; Llama-2 ran at the transformers default 50. We set 50
       and clear min_p so the decoding rule is identical across models.
2. kaggle_run._load_split  -- when FADE_TEST_DATASET names a GSM-Symbolic variant,
   split='test' returns that dataset instead of GSM8K test. split='train' is
   ALWAYS GSM8K train, so seeds, pool and detector training never move.
3. kaggle_run.verify_identity_and_access -- Qwen is not gated. A missing or
   failing HF token is a warning for an ungated model, not a fatal error.

Everything written by a run records the model id, dtype and dataset in
nm_provenance.json next to the store (see record_provenance).
"""
from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import kaggle_run as K          # noqa: E402
import generation as G          # noqa: E402

_ORIG_LOAD_MODEL = K.load_model
_ORIG_LOAD_SPLIT = K._load_split
_ORIG_VERIFY = K.verify_identity_and_access
_PATCHED = False

# top_k Llama-2 effectively ran with (transformers default; its generation_config
# sets none). Recorded so the paper can state the decoding rule exactly.
TOP_K_NORMALISED = 50

# ---------------------------------------------------------------------------
# [FIX 2026-12 / NEW-MODEL] MODEL PRESETS. The main model is Qwen3.5-4B (Apache-2.0,
# ungated: no Hugging Face permission request needed). Qwen3.5-9B is the larger
# option; in fp16 it is ~19 GB of weights, more than one 16 GB T4, so it runs
# either over BOTH T4s (device_map='auto') or in 4-bit on one (FADE_QUANT=4bit).
# Pass a preset name or any HF id to --model; FADE_MODEL sets the default.
# ---------------------------------------------------------------------------
MODEL_PRESETS = {
    "qwen35-0.8b": {"id": "Qwen/Qwen3.5-0.8B", "device_map": "single", "quant": "none"},
    "qwen35-2b": {"id": "Qwen/Qwen3.5-2B", "device_map": "single", "quant": "none"},
    "qwen35-4b": {"id": "Qwen/Qwen3.5-4B", "device_map": "single", "quant": "none"},
    "qwen35-9b": {"id": "Qwen/Qwen3.5-9B", "device_map": "auto", "quant": "none"},
    "qwen35-9b-4bit": {"id": "Qwen/Qwen3.5-9B", "device_map": "single", "quant": "4bit"},
    "llama2-7b-chat": {"id": "meta-llama/Llama-2-7b-chat-hf", "device_map": "auto", "quant": "none"},
}
DEFAULT_MODEL = os.environ.get("FADE_MODEL", "qwen35-4b")


_ACTIVE: dict = {}          # the preset chosen on the command line (main / nm_pilot)


def activate(name: str | None) -> str:
    """Resolve a preset or id, remember its settings, set K.MODEL_ID. -> HF id."""
    hf_id, preset = resolve_model(name)
    _ACTIVE.clear()
    _ACTIVE.update(preset, id=hf_id)
    K.MODEL_ID = hf_id
    return hf_id


def resolve_model(name: str | None) -> tuple[str, dict]:
    """preset name or HF id -> (hf_id, settings). Env vars override presets:
    FADE_QUANT=none|4bit|8bit, FADE_DEVICE_MAP=single|auto."""
    name = name or DEFAULT_MODEL
    preset = dict(MODEL_PRESETS.get(name.lower(), {}))
    hf_id = preset.pop("id", name)
    if not preset:                                   # a raw HF id
        big = any(t in hf_id.lower() for t in ("-7b", "-8b", "-9b", "-13b", "-14b"))
        preset = {"device_map": "auto" if big else "single", "quant": "none"}
    preset["quant"] = os.environ.get("FADE_QUANT", preset["quant"]).lower()
    preset["device_map"] = os.environ.get("FADE_DEVICE_MAP", preset["device_map"]).lower()
    return hf_id, preset


# Decoding for NON-Llama-2 models. generation.py's REPETITION_PENALTY (1.15) was
# tuned on Llama-2 base/chat to stop greedy loops. Qwen's model card asks for
# repetition_penalty=1.0, and a multiplicative penalty on every token already in
# the context taxes exactly what arithmetic re-uses -- digits and operators. The
# pilot runs both values side by side (one per T4) and reports which to keep;
# FADE_REPETITION_PENALTY sets it for every other script.
REPETITION_PENALTY = os.environ.get("FADE_REPETITION_PENALTY")   # None -> keep 1.15
# Loop detection: 'block' for chat models (see loopguard.MODE).
LOOPGUARD_MODE = os.environ.get("FADE_LOOPGUARD", "block")
# Default test set for non-Llama-2 models (Llama-2 keeps GSM8K test).
DEFAULT_TEST_DATASET = "gsm8k_platinum"


def _settings() -> dict:
    preset = dict(_ACTIVE) if _ACTIVE.get("id") == K.MODEL_ID else resolve_model(K.MODEL_ID)[1]
    preset.pop("id", None)
    return {"model": K.MODEL_ID, **preset,
            "dtype": os.environ.get("FADE_DTYPE", "fp16"),
            "repetition_penalty": float(G.REPETITION_PENALTY),
            "loopguard": __import__("loopguard").MODE,
            "test_dataset": _test_dataset()}


def _test_dataset() -> str:
    d = os.environ.get("FADE_TEST_DATASET")
    if d:
        return d.strip().lower()
    return "gsm8k" if is_legacy_llama2(K.MODEL_ID) else DEFAULT_TEST_DATASET


def apply_decoding_settings() -> None:
    """Non-Llama-2 only: repetition penalty and loop-guard mode."""
    import loopguard
    if is_legacy_llama2(K.MODEL_ID):
        return
    if REPETITION_PENALTY is not None:
        G.REPETITION_PENALTY = float(REPETITION_PENALTY)
    loopguard.MODE = LOOPGUARD_MODE
    print(f"  [NM-3] decoding: repetition_penalty={G.REPETITION_PENALTY} | "
          f"loopguard={loopguard.MODE}")


def is_legacy_llama2(model_id: str) -> bool:
    return "llama-2" in (model_id or "").lower()


def _wrap_chat_template(tok):
    """Every apply_chat_template call defaults to enable_thinking=False."""
    if getattr(tok, "_nm_wrapped", False):
        return tok
    orig = tok.apply_chat_template

    def apply_chat_template(conversation, *args, **kwargs):
        kwargs.setdefault("enable_thinking", False)
        return orig(conversation, *args, **kwargs)

    tok.apply_chat_template = apply_chat_template
    tok._nm_wrapped = True
    return tok


MAX_PROMPT_TOKENS = int(os.environ.get("FADE_MAX_PROMPT_TOKENS", "16384"))


def raise_prompt_limit(limit: int = MAX_PROMPT_TOKENS) -> None:
    """[NM-2] generation.py truncates every prompt at a hard-coded 3072 tokens, and
    the tokenizer truncates from the RIGHT -- the end of the prompt, where the live
    question and the assistant turn sit. Llama-2 prompts stayed under it. Qwen's own
    pool exemplars are much longer, so 35 of the first 500 Qwen train prompts
    (7%) were cut, and those traces were right 11% of the time against 72% for the
    rest: the model was answering a question it never saw.

    Rebuilds ExemplarGenerator._run_model from its own source with 3072 replaced by
    `limit` (Qwen3.5 has a 262k context). Nothing else in the method changes, and
    Llama-2 never calls this, so its path stays byte-identical to the paper's."""
    import inspect
    import textwrap
    cls = G.ExemplarGenerator
    if getattr(cls._run_model, "_nm_limit", None) == limit:
        return
    src = textwrap.dedent(inspect.getsource(cls._run_model))
    if src.count("3072") != 3:
        raise SystemExit("  STOP: generation._run_model changed; cannot raise the 3072 prompt limit safely")
    src = src.replace("3072", "_NM_MAX_PROMPT_TOKENS")
    G._NM_MAX_PROMPT_TOKENS = int(limit)
    ns = {}
    exec(compile(src, "<nm_patch:_run_model>", "exec"), G.__dict__, ns)
    fn = ns["_run_model"]
    fn._nm_limit = limit
    cls._run_model = fn
    print(f"  [NM-2] prompt truncation limit raised 3072 -> {limit} tokens (non-Llama-2 only)")


def load_model(token):
    """Drop-in for kaggle_run.load_model. Llama-2 -> the original, untouched."""
    if is_legacy_llama2(K.MODEL_ID):
        return _ORIG_LOAD_MODEL(token)
    raise_prompt_limit()
    apply_decoding_settings()
    if _ACTIVE.get("id") == K.MODEL_ID:
        hf_id, preset = K.MODEL_ID, dict(_ACTIVE)
    else:
        hf_id, preset = resolve_model(K.MODEL_ID)
    K.MODEL_ID = hf_id
    import time
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    transformers.logging.set_verbosity_error()
    mid = K.MODEL_ID
    dt_name = os.environ.get("FADE_DTYPE", "fp16").lower()
    dtype = {"fp16": torch.float16, "fp32": torch.float32,
             "bf16": torch.bfloat16}[dt_name]
    print(f"\nLoading {mid} ({dt_name}) via nm_patch "
          f"| transformers {transformers.__version__} | torch {torch.__version__}")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(mid, token=token)
    if getattr(tok, "chat_template", None) is None:
        try:                                    # multimodal repos keep it on the processor
            from transformers import AutoProcessor
            proc = AutoProcessor.from_pretrained(mid, token=token)
            tok.chat_template = (getattr(proc, "chat_template", None)
                                 or getattr(getattr(proc, "tokenizer", None), "chat_template", None))
        except Exception as e:
            print(f"  (processor chat template unavailable: {e})")
    if getattr(tok, "chat_template", None) is None:
        raise SystemExit(f"  STOP: {mid} has no chat template -- cannot run chat mode.")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    _wrap_chat_template(tok)

    # one GPU is enough for a 4B model in fp16; fp32 or a 9B model needs both T4s
    n_gpu = torch.cuda.device_count()
    single = preset["device_map"] == "single" and dt_name != "fp32" and n_gpu >= 1
    device_map = {"": 0} if single else "auto"
    kw = dict(token=token, device_map=device_map)
    if preset["quant"] in ("4bit", "8bit"):
        from transformers import BitsAndBytesConfig     # pip install bitsandbytes
        kw["quantization_config"] = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
            if preset["quant"] == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
        kw["device_map"] = {"": 0}
    print(f"  placement: device_map={kw['device_map']} | quant={preset['quant']} | GPUs={n_gpu}")
    model = None
    # Qwen3.5 checkpoints are vision-language; AutoModelForCausalLM loads the text
    # model only (less memory). The multimodal classes are fallbacks.
    for cls_name in ("AutoModelForCausalLM", "AutoModelForMultimodalLM",
                     "AutoModelForImageTextToText"):
        if not hasattr(transformers, cls_name):
            continue
        try:
            cls = getattr(transformers, cls_name)
            try:
                model = cls.from_pretrained(mid, dtype=dtype, **kw)
            except TypeError:
                model = cls.from_pretrained(mid, torch_dtype=dtype, **kw)
            print(f"  loaded as {cls_name} -> {type(model).__name__}")
            break
        except Exception as e:
            print(f"  {cls_name} failed: {str(e)[:200]}")
    if model is None:
        raise SystemExit(f"  STOP: could not load {mid}")
    model.eval()

    gc = model.generation_config
    before = {k: getattr(gc, k, None) for k in ("top_k", "min_p", "top_p",
                                                "temperature", "repetition_penalty")}
    gc.top_k = TOP_K_NORMALISED
    if hasattr(gc, "min_p"):
        gc.min_p = None
    print(f"  generation_config normalised: top_k {before['top_k']} -> {gc.top_k}, "
          f"min_p {before['min_p']} -> None  (temperature/top_p/repetition_penalty "
          f"are set per call by generation.py)")

    G.set_chat_mode(True)
    print(f"  loaded in {time.time() - t0:.0f}s on {next(model.parameters()).device} "
          f"| cuda={torch.cuda.is_available()} | CHAT_MODE=True (forced) | "
          f"enable_thinking=False")
    return model, tok


def _load_split(split, n_needed=None):
    ds = _test_dataset()
    if split == "test" and ds not in ("", "gsm8k"):
        import nm_data
        print(f"\nLoading {ds} as the TEST split (nm_patch; train stays GSM8K)")
        return nm_data.load_test(ds, n_needed)          # [FIX 2026-12] Platinum / Plus / Symbolic
    return _ORIG_LOAD_SPLIT(split, n_needed)


def verify_identity_and_access(token):
    try:
        return _ORIG_VERIFY(token)
    except SystemExit:
        if is_legacy_llama2(K.MODEL_ID):
            raise
        try:
            from huggingface_hub import HfApi
            HfApi().model_info(K.MODEL_ID)
            print(f"  (HF identity check failed, but {K.MODEL_ID} is public -- continuing)")
        except Exception as e:
            print(f"  !! {K.MODEL_ID} not reachable without a token: {e}")
            raise


_ORIG_RETRY_ONCE = K.retry_once


def retry_once(*args, **kwargs):
    """[NM-1] BUG FIX for kaggle_run.py on main. run_full logs a retry with
        _detail_record(..., **retry_once.last_accept, ..., hash_appended=_happ, ...)
    and last_accept (apply_cure's meta) ALSO carries 'hash_appended', so the very
    first retry raises 'got multiple values for keyword argument hash_appended'
    and the train run dies. The two values are the same number (retry_once returns
    meta['hash_appended'] as _happ), so dropping the duplicate loses nothing.
    Fix it in kaggle_run.py itself by excluding the key in that dict comprehension."""
    out = _ORIG_RETRY_ONCE(*args, **kwargs)
    la = dict(getattr(_ORIG_RETRY_ONCE, "last_accept", None) or {})
    la.pop("hash_appended", None)
    retry_once.last_accept = la
    return out


def apply():
    global _PATCHED
    if _PATCHED:
        return
    K.load_model = load_model
    K._load_split = _load_split
    K.verify_identity_and_access = verify_identity_and_access
    K.retry_once = retry_once
    _PATCHED = True
    print(f"  [nm_patch] active | FADE_DTYPE={os.environ.get('FADE_DTYPE', 'fp16')} "
          f"| FADE_TEST_DATASET={_test_dataset()} | FADE_MODEL default={DEFAULT_MODEL}")


def record_provenance(store_dir, **extra):
    """nm_provenance.json: which model, dtype, dataset and library versions wrote
    this store. Merged, never overwritten, so each stage adds its own entry."""
    p = Path(store_dir) / "nm_provenance.json"
    blob = {}
    if p.exists():
        try:
            blob = json.loads(p.read_text())
        except Exception:
            blob = {}
    entry = {"model": K.MODEL_ID, "dtype": os.environ.get("FADE_DTYPE", "fp16"),
             "test_dataset": _test_dataset(),
             "settings": _settings(),
             "top_k_normalised": TOP_K_NORMALISED,
             "chat_mode": bool(G.CHAT_MODE), "enable_thinking": False}
    try:
        import torch
        import transformers
        entry.update({"transformers": transformers.__version__, "torch": torch.__version__})
    except Exception:
        pass
    entry.update(extra)
    blob.setdefault("stages", []).append(entry)
    Path(store_dir).mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(blob, indent=2))


# scripts whose argparse accepts --model
_TAKES_MODEL = {"kaggle_run.py", "run_ctc_validate.py", "run_mpv.py", "run_baselines.py",
                "nm_smoke.py", "nm_pilot.py"}


def _store_arg(argv):
    for flag in ("--store-dir", "--store"):
        if flag in argv:
            i = argv.index(flag)
            if i + 1 < len(argv):
                return argv[i + 1]
    return None


def main():
    # scripts that `import nm_patch` must get THIS module (with its active preset),
    # not a second copy loaded from disk
    sys.modules.setdefault("nm_patch", sys.modules[__name__])
    if len(sys.argv) < 2:
        raise SystemExit("usage: python nm_patch.py <script.py> [args...]")
    script = sys.argv[1]
    args = sys.argv[2:]
    apply()
    path = Path(script)
    if not path.is_absolute():
        path = REPO_DIR / path
    store = _store_arg(args)
    if "--model" in args:
        i = args.index("--model")
        args[i + 1] = activate(args[i + 1])       # scripts see the HF id, not the preset
    else:                                         # [FIX 2026-12] default: Qwen3.5-4B
        activate(None)
        args += ["--model", K.MODEL_ID] if path.name in _TAKES_MODEL else []
    if store:
        try:
            record_provenance(store, script=path.name, argv=args)
        except Exception as e:
            print(f"  (provenance not recorded: {e})")
    sys.argv = [str(path)] + args
    if path.name == "kaggle_run.py":
        K.main()                 # the imported (patched) module, not a fresh copy
    else:
        runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
