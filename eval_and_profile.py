import argparse
import functools
import gc
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from orthoevo_moe import (
    ModalityMaskContext,
    collect_moe_losses,
    load_orthoevo_adapter,
    set_moe_collect_diagnostics,
)


BACKBONE_SPECS = {
    "qwen2_vl_2b": {
        "display_name": "Qwen2-VL-2B",
        "total_base_params": 2_208_985_600,
        "num_layers": 28,
        "d_model": 1536,
        "d_ffn": 8960,
        "num_ffn_projs": 3,
    },
    "llava_1_5_7b": {
        "display_name": "LLaVA-1.5-7B",
        "total_base_params": 7_063_427_072,
        "num_layers": 32,
        "d_model": 4096,
        "d_ffn": 11008,
        "num_ffn_projs": 3,
    },
}

TASK_TO_METRIC_TAG = {
    "vqav2_val": "Vqa",
    "vqav2_val_lite": "Vqa",
    "gqa": "Gqa",
    "gqa_lite": "Gqa",
    "textvqa_val": "Textvqa",
    "textvqa_val_lite": "Textvqa",
    "pope": "Pope",
    "mme": "Mme",
    "mme_perception": "Mme",
    "mmbench_en_dev": "Mmb",
    "mmbench_en_dev_lite": "Mmb",
    "scienceqa_img": "Sqa",
    "ai2d": "Ai2d",
    "mmstar": "Mmstar",
}


def compute_backbone_complexity(
    spec: Dict,
    num_vision_experts: int = 4,
    num_text_experts: int = 4,
    rank: int = 16,
    top_k: int = 2,
    use_shared_expert: bool = True,
) -> Dict:
    L = spec["num_layers"]
    d_model = spec["d_model"]
    d_ffn = spec["d_ffn"]
    n_proj = spec["num_ffn_projs"]
    N_total_spec = num_vision_experts + num_text_experts
    N_all = N_total_spec + (1 if use_shared_expert else 0)

    params_per_expert_per_layer = n_proj * rank * (d_model + d_ffn)
    d_in_sum = 2 * d_model + d_ffn
    router_params_per_layer = d_in_sum * (N_total_spec + (1 if use_shared_expert else 0)) + (
        n_proj if use_shared_expert else 0
    )

    trainable_lora_total = L * (N_all * params_per_expert_per_layer + router_params_per_layer)
    active_experts = top_k + (1 if use_shared_expert else 0)
    active_lora_per_token = L * (active_experts * params_per_expert_per_layer + router_params_per_layer)
    std_lora_params = L * params_per_expert_per_layer

    static_router_per_layer = d_in_sum * N_total_spec
    static_train = L * (N_total_spec * params_per_expert_per_layer + static_router_per_layer)
    static_active = L * (top_k * params_per_expert_per_layer + static_router_per_layer)

    evomoe_router_per_layer = sum(
        din * N_total_spec + (din * max(din // 4, 16) + max(din // 4, 16)) + (max(din // 4, 16) * N_total_spec + N_total_spec)
        for din in (d_model, d_model, d_ffn)
    )
    evomoe_train = L * (N_total_spec * params_per_expert_per_layer + evomoe_router_per_layer)
    evomoe_active = L * (top_k * params_per_expert_per_layer + evomoe_router_per_layer)

    full_ffn_single_layer = n_proj * d_model * d_ffn
    full_ffn_moe_added = L * (N_total_spec - 1) * full_ffn_single_layer

    M_v = num_vision_experts * rank
    M_t = num_text_experts * rank
    orthoevo_gram_bytes = L * n_proj * (M_v * M_v + M_t * M_t) * 4
    full_ffn_gram_bytes = L * N_total_spec * (2 * d_ffn * d_ffn + d_model * d_model) * 4

    orthoevo_m_over_d = M_v / float(d_model)
    full_ffn_m_over_d = (num_vision_experts * d_ffn) / float(d_model)

    base_p = spec["total_base_params"]
    return {
        "display_name": spec["display_name"],
        "base_params_B": round(base_p / 1e9, 2),
        "std_lora_params_M": round(std_lora_params / 1e6, 2),
        "static_train_params_M": round(static_train / 1e6, 2),
        "static_active_params_M": round(static_active / 1e6, 2),
        "evomoe_train_params_M": round(evomoe_train / 1e6, 2),
        "evomoe_active_params_M": round(evomoe_active / 1e6, 2),
        "trainable_params_M": round(trainable_lora_total / 1e6, 2),
        "trainable_pct": round(100.0 * trainable_lora_total / base_p, 2),
        "active_lora_params_M": round(active_lora_per_token / 1e6, 2),
        "active_pct": round(100.0 * active_lora_per_token / base_p, 2),
        "full_ffn_moe_added_B": round(full_ffn_moe_added / 1e9, 2),
        "orthoevo_gram_mem_MB": round(orthoevo_gram_bytes / (1024 ** 2), 2),
        "full_ffn_gram_mem_GB": round(full_ffn_gram_bytes / (1024 ** 3), 2),
        "gram_mem_reduction_x": round(full_ffn_gram_bytes / float(orthoevo_gram_bytes), 0),
        "orthoevo_m_over_d": round(orthoevo_m_over_d, 4),
        "full_ffn_m_over_d": round(full_ffn_m_over_d, 1),
    }


def run_analytical_mode(args: argparse.Namespace) -> None:
    report = {
        "config": {
            "num_vision_experts": args.num_vision_experts,
            "num_text_experts": args.num_text_experts,
            "rank": args.rank,
            "top_k": args.top_k,
            "use_shared_expert": True,
        },
        "backbones": {},
    }
    for key, spec in BACKBONE_SPECS.items():
        res = compute_backbone_complexity(
            spec,
            num_vision_experts=args.num_vision_experts,
            num_text_experts=args.num_text_experts,
            rank=args.rank,
            top_k=args.top_k,
            use_shared_expert=True,
        )
        report["backbones"][key] = res
        print(
            f"[{res['display_name']}] Base={res['base_params_B']}B | "
            f"Trainable={res['trainable_params_M']}M ({res['trainable_pct']}%) | "
            f"Active={res['active_lora_params_M']}M ({res['active_pct']}%) | "
            f"Gram Mem={res['orthoevo_gram_mem_MB']} MB vs Full-FFN {res['full_ffn_gram_mem_GB']} GB "
            f"({res['gram_mem_reduction_x']:.0f}x reduction)"
        )

    Path("results").mkdir(parents=True, exist_ok=True)
    Path("results/analytical_complexity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved exact analytical complexity report to results/analytical_complexity.json")


def _infer_image_token_id(model, processor=None) -> int:
    for obj in (getattr(model, "config", None), processor):
        if obj is None:
            continue
        for attr in ("image_token_id", "image_token_index"):
            val = getattr(obj, attr, None)
            if isinstance(val, int):
                return val
    if processor is not None:
        tok = getattr(processor, "tokenizer", processor)
        for token_str in ("<|image_pad|>", "<image>"):
            tid = tok.convert_tokens_to_ids(token_str)
            if isinstance(tid, int) and tid >= 0:
                return tid
    return 151655 if "qwen" in type(model).__name__.lower() else 32000


def attach_modality_mask_hooks(model, image_token_id: int):
    """Wrap model.forward and model.generate so ModalityMaskContext tracks image_token_id dynamically."""
    if getattr(model, "_orthoevo_hooks_attached", False):
        return model

    orig_forward = model.forward

    @functools.wraps(orig_forward)
    def wrapped_forward(*args, **kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args and torch.is_tensor(args[0]) and args[0].dtype in (
            torch.long,
            torch.int32,
            torch.int64,
        ):
            input_ids = args[0]

        if torch.is_tensor(input_ids):
            mask = torch.where(
                input_ids == image_token_id,
                torch.zeros_like(input_ids, dtype=torch.long),
                torch.ones_like(input_ids, dtype=torch.long),
            )
            with ModalityMaskContext.use(mask):
                return orig_forward(*args, **kwargs)
        return orig_forward(*args, **kwargs)

    model.forward = wrapped_forward

    if hasattr(model, "generate"):
        orig_generate = model.generate

        @functools.wraps(orig_generate)
        def wrapped_generate(*args, **kwargs):
            input_ids = kwargs.get("input_ids")
            if input_ids is None and args and torch.is_tensor(args[0]) and args[0].dtype in (
                torch.long,
                torch.int32,
                torch.int64,
            ):
                input_ids = args[0]
            if torch.is_tensor(input_ids):
                mask = torch.where(
                    input_ids == image_token_id,
                    torch.zeros_like(input_ids, dtype=torch.long),
                    torch.ones_like(input_ids, dtype=torch.long),
                )
                with ModalityMaskContext.use(mask):
                    return orig_generate(*args, **kwargs)
            return orig_generate(*args, **kwargs)

        model.generate = wrapped_generate

    model._orthoevo_hooks_attached = True
    return model


def _extract_lmms_task_score(task_name: str, task_dict: Dict) -> Optional[float]:
    if not isinstance(task_dict, dict):
        return None
    t_lower = task_name.lower()

    if t_lower.startswith("mme"):
        for pk in ("mme_perception_score,none", "mme_perception_score"):
            if pk in task_dict and isinstance(task_dict[pk], (int, float)):
                return round(float(task_dict[pk]), 2)
        for k, v in task_dict.items():
            kl = k.lower()
            if "perception" in kl and "_stderr" not in kl and isinstance(v, (int, float)):
                return round(float(v), 2)

    if t_lower.startswith("pope"):
        preferred_keys = [
            "pope_f1_score,none",
            "pope_f1_score",
            "pope_accuracy,none",
            "pope_accuracy",
            "f1,none",
            "acc,none",
            "accuracy,none",
        ]
    elif t_lower.startswith("mmstar"):
        preferred_keys = [
            "average,none",
            "average",
            "mmstar_average,none",
            "overall,none",
            "acc,none",
            "exact_match,none",
            "accuracy,none",
        ]
    elif t_lower.startswith("mmbench"):
        preferred_keys = [
            "gpt_eval_score,none",
            "gpt_eval_score",
            "acc,none",
            "accuracy,none",
            "exact_match,none",
        ]
    else:
        preferred_keys = [
            "exact_match,none",
            "acc,none",
            "acc_norm,none",
            "accuracy,none",
            "f1,none",
            "submission,none",
            "score,none",
        ]

    for pk in preferred_keys:
        if pk in task_dict and isinstance(task_dict[pk], (int, float)):
            val = float(task_dict[pk])
            return round(val * 100.0 if val <= 1.0 else val, 2)

    if t_lower.startswith("mmstar"):
        for k, v in task_dict.items():
            kl = k.lower()
            if ("average" in kl or "overall" in kl) and "_stderr" not in kl and isinstance(v, (int, float)):
                val = float(v)
                return round(val * 100.0 if val <= 1.0 else val, 2)

    skip_tokens = ("alias", "_stderr", "yes_ratio", "precision", "recall")
    for k, v in task_dict.items():
        kl = k.lower()
        if any(st in kl for st in skip_tokens):
            continue
        if isinstance(v, (int, float)):
            val = float(v)
            return round(val * 100.0 if (not t_lower.startswith("mme") and val <= 1.0) else val, 2)
    return None


def _profile_model_throughput_and_diagnostics(
    model,
    tokenizer,
    moe_modules: List,
    image_tid: int,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    device = next(model.parameters()).device
    if moe_modules:
        set_moe_collect_diagnostics(moe_modules, False)

    prompt = "Describe the main object in the scene concisely."
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    total_gen_tokens = 0
    with torch.no_grad():
        for _ in range(5):
            gen_ids = model.generate(**inputs, max_new_tokens=32, do_sample=False)
            total_gen_tokens += max(0, int(gen_ids.size(1) - inputs["input_ids"].size(1)))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gen_elapsed = max(time.time() - t0, 1e-6)
    tokens_per_sec = round(total_gen_tokens / gen_elapsed, 1)

    diagnostics: Dict[str, float] = {}
    has_moe_diag = any(hasattr(m, "compute_orthogonal_penalty") for m in moe_modules)
    if moe_modules and has_moe_diag:
        set_moe_collect_diagnostics(moe_modules, True)
        diag_records: List[Dict[str, float]] = []
        with torch.no_grad():
            seq_len = 24
            dummy_ids = torch.randint(10, 1000, (2, seq_len), device=device)
            dummy_ids[:, :12] = image_tid
            mask = torch.where(dummy_ids == image_tid, 0, 1).long()
            embed_layer = model.get_input_embeddings()
            dummy_embeds = embed_layer(torch.clamp(dummy_ids, max=embed_layer.num_embeddings - 1))
            lm_target = getattr(model, "model", model)
            try:
                with ModalityMaskContext.use(mask):
                    if hasattr(lm_target, "language_model"):
                        _ = lm_target.language_model(inputs_embeds=dummy_embeds)
                    else:
                        _ = model(inputs_embeds=dummy_embeds)
                stats = collect_moe_losses(moe_modules)
                diag_records.append({k: float(v.item()) for k, v in stats.items()})
            except Exception:
                pass
        if diag_records:
            for k in diag_records[0]:
                diagnostics[k] = round(sum(r[k] for r in diag_records) / len(diag_records), 5)
        set_moe_collect_diagnostics(moe_modules, False)

    return tokens_per_sec, diagnostics


def _build_lmms_model_args(
    model_cls,
    model_name_or_path: str,
    lmms_model_type: str,
    bf16: bool,
    max_pixels: int,
    num_gpus: int,
) -> str:
    import inspect

    explicit_params = set()
    sig_known = False
    if model_cls is not None:
        try:
            sig = inspect.signature(model_cls.__init__)
            explicit_params = {
                name
                for name, p in sig.parameters.items()
                if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            }
            sig_known = True
        except Exception:
            sig_known = False

    def _supports_explicit(name: str) -> bool:
        return (not sig_known) or (name in explicit_params)

    dtype_str = "bfloat16" if bf16 else "float32"
    arg_parts = [f"pretrained={model_name_or_path}"]
    if sig_known:
        if "dtype" in explicit_params:
            arg_parts.append(f"dtype={dtype_str}")
        elif "torch_dtype" in explicit_params:
            arg_parts.append(f"torch_dtype={dtype_str}")
    if "qwen" in lmms_model_type.lower() and _supports_explicit("max_pixels"):
        arg_parts.append(f"max_pixels={max_pixels}")
    if num_gpus > 1 and _supports_explicit("device_map"):
        arg_parts.append("device_map=auto")
    return ",".join(arg_parts)


def _run_lmms_eval_backend(args: argparse.Namespace) -> Dict:
    import lmms_eval
    from lmms_eval import evaluator
    import transformers

    has_adapter = bool(args.adapter_path and args.adapter_path.lower() != "none")
    holder: Dict = {"model": None, "moe_modules": [], "moe_config": {}}
    originals: List[Tuple[object, str, bool, object]] = []

    candidate_classes = []
    for cls_name in (
        "Qwen2VLForConditionalGeneration",
        "LlavaForConditionalGeneration",
        "AutoModelForVision2Seq",
        "AutoModelForImageTextToText",
        "AutoModelForCausalLM",
    ):
        cls_obj = getattr(transformers, cls_name, None)
        if cls_obj is not None and hasattr(cls_obj, "from_pretrained"):
            candidate_classes.append(cls_obj)

    for cls_obj in candidate_classes:
        in_dict = "from_pretrained" in cls_obj.__dict__
        raw_attr = cls_obj.__dict__.get("from_pretrained")
        orig_fp = cls_obj.from_pretrained
        originals.append((cls_obj, "from_pretrained", in_dict, raw_attr))

        def make_patched(orig_callable, cls_label: str):
            def patched_from_pretrained(*fp_args, **fp_kwargs):
                model = orig_callable(*fp_args, **fp_kwargs)
                if not getattr(model, "_orthoevo_intercepted", False):
                    model._orthoevo_intercepted = True
                    holder["model"] = model
                    if has_adapter:
                        moe_modules, moe_cfg = load_orthoevo_adapter(model, args.adapter_path, target_stage=2)
                        set_moe_collect_diagnostics(moe_modules, False)
                        model.eval()
                        image_tid = _infer_image_token_id(model)
                        attach_modality_mask_hooks(model, image_tid)
                        holder["moe_modules"] = moe_modules
                        holder["moe_config"] = moe_cfg
                        print(
                            f"[OrthoEvo] Intercepted {cls_label}.from_pretrained and loaded "
                            f"{len(moe_modules)} adapter layers."
                        )
                    else:
                        print(f"[OrthoEvo] Intercepted {cls_label}.from_pretrained (base model).")
                return model

            return staticmethod(patched_from_pretrained)

        cls_obj.from_pretrained = make_patched(orig_fp, cls_obj.__name__)

    model_cls = None
    try:
        model_cls = lmms_eval.models.get_model(args.lmms_model_type)
    except Exception:
        try:
            model_cls = lmms_eval.api.registry.get_model(args.lmms_model_type)
        except Exception:
            model_cls = None

    model_args = _build_lmms_model_args(
        model_cls=model_cls,
        model_name_or_path=args.model_name_or_path,
        lmms_model_type=args.lmms_model_type,
        bf16=args.bf16,
        max_pixels=args.max_pixels,
        num_gpus=args.num_gpus,
    )
    print(f"[OrthoEvo] lmms_eval model_args={model_args}")

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    ds_patches: List[Tuple[object, str, object]] = []
    try:
        import datasets
        import datasets.load
        import huggingface_hub

        get_tok_fn = getattr(huggingface_hub, "get_token", None)
        hf_tok = get_tok_fn() if callable(get_tok_fn) else None
        if not hf_tok:
            def _make_no_token_wrapper(orig_fn):
                @functools.wraps(orig_fn)
                def _wrapped(*d_args, **d_kwargs):
                    if d_kwargs.get("token") is True:
                        d_kwargs = dict(d_kwargs)
                        d_kwargs["token"] = False
                    return orig_fn(*d_args, **d_kwargs)

                return _wrapped

            for mod_obj in (datasets, datasets.load):
                for fn_name in ("load_dataset", "load_dataset_builder"):
                    if hasattr(mod_obj, fn_name):
                        orig_fn = getattr(mod_obj, fn_name)
                        ds_patches.append((mod_obj, fn_name, orig_fn))
                        setattr(mod_obj, fn_name, _make_no_token_wrapper(orig_fn))
            if ds_patches:
                print("[OrthoEvo] No HF token detected; coercing lmms-eval token=True -> token=False for public benchmarks.")
    except Exception:
        pass

    results_raw: Dict[str, Dict] = {}
    out_dir = Path(args.eval_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_path = out_dir / "eval_partial.json"
    if args.max_eval_samples is None and partial_path.exists():
        try:
            loaded_partial = json.loads(partial_path.read_text(encoding="utf-8"))
            if isinstance(loaded_partial, dict):
                results_raw = loaded_partial
        except Exception:
            results_raw = {}

    if not (hasattr(lmms_eval, "evaluator") and hasattr(evaluator, "simple_evaluate")):
        raise RuntimeError("lmms_eval.evaluator.simple_evaluate not found in installed lmms-eval.")

    eff_batch_size = int(args.eval_batch_size)
    if "llava" in args.lmms_model_type.lower() and eff_batch_size > 1:
        print(
            f"[OrthoEvo] Coercing eval_batch_size {eff_batch_size} -> 1 for lmms-eval "
            f"'{args.lmms_model_type}' (upstream requires batch_size_per_gpu == 1)."
        )
        eff_batch_size = 1

    ran_any_task = False
    t0 = time.time()
    try:
        for idx, task_name in enumerate(tasks):
            if task_name in results_raw and isinstance(results_raw[task_name], dict) and results_raw[task_name]:
                print(f"[OrthoEvo] Reusing cached task result ({idx + 1}/{len(tasks)}): {task_name}")
                continue

            if holder.get("model") is not None:
                holder["model"] = None
                holder["moe_modules"] = []
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            t_task = time.time()
            eval_kwargs = dict(
                model=args.lmms_model_type,
                model_args=model_args,
                tasks=[task_name],
                batch_size=str(eff_batch_size),
                device="cuda" if torch.cuda.is_available() else "cpu",
                limit=args.max_eval_samples,
                log_samples=False,
            )
            res_t = evaluator.simple_evaluate(**eval_kwargs)
            ran_any_task = True
            task_res = res_t.get("results", {}).get(task_name, {})
            results_raw[task_name] = task_res
            del res_t

            task_elapsed = time.time() - t_task
            score_preview = _extract_lmms_task_score(task_name, task_res)
            tag_preview = TASK_TO_METRIC_TAG.get(task_name, task_name)
            print(
                f"[OrthoEvo] Completed task {idx + 1}/{len(tasks)}: "
                f"{task_name} -> {tag_preview}={score_preview} ({task_elapsed:.1f}s)"
            )
            if args.max_eval_samples is None:
                partial_path.write_text(json.dumps(results_raw, indent=2, default=str), encoding="utf-8")
    finally:
        for mod_obj, fn_name, orig_fn in reversed(ds_patches):
            setattr(mod_obj, fn_name, orig_fn)
        for cls_obj, attr, in_dict, raw_val in reversed(originals):
            if in_dict:
                setattr(cls_obj, attr, raw_val)
            elif attr in cls_obj.__dict__:
                delattr(cls_obj, attr)

    if has_adapter and ran_any_task and not holder["moe_modules"]:
        raise RuntimeError(
            "OrthoEvo adapter hook was not triggered during lmms-eval model loading! "
            f"Verify lmms_model_type={args.lmms_model_type} uses transformers from_pretrained."
        )

    elapsed = max(time.time() - t0, 1e-6)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

    tokens_per_sec: Optional[float] = None
    diagnostics: Dict[str, float] = {}
    if holder.get("model") is not None:
        try:
            tok = transformers.AutoTokenizer.from_pretrained(
                args.model_name_or_path, trust_remote_code=True, local_files_only=args.local_files_only
            )
            image_tid = _infer_image_token_id(holder["model"], tok)
            tokens_per_sec, diagnostics = _profile_model_throughput_and_diagnostics(
                holder["model"], tok, holder["moe_modules"], image_tid
            )
        except Exception as exc:
            print(f"[OrthoEvo] Skipped optional post-eval throughput/diagnostics probe: {exc}")

    moe_config = dict(holder.get("moe_config", {}))
    holder.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    benchmarks: Dict[str, Optional[float]] = {}
    for task_name in tasks:
        metric_tag = TASK_TO_METRIC_TAG.get(task_name, task_name)
        t_res = results_raw.get(task_name, {})
        benchmarks[metric_tag] = _extract_lmms_task_score(task_name, t_res)

    profiling: Dict[str, object] = {
        "peak_vram_gb": peak_vram_gb,
        "eval_wall_seconds": round(elapsed, 2),
    }
    if tokens_per_sec is not None:
        profiling["tokens_per_sec"] = tokens_per_sec

    return {
        "backend": "lmms_eval",
        "model_name_or_path": args.model_name_or_path,
        "adapter_path": args.adapter_path,
        "benchmarks": benchmarks,
        "diagnostics": diagnostics,
        "raw_results": results_raw,
        "profiling": profiling,
        "moe_config": moe_config,
    }


def _extract_choice_letter(text: str) -> str:
    cleaned = text.strip().upper()
    m = re.match(r"^\(?([A-E])\)?[\.\s\:]", cleaned)
    if m:
        return m.group(1)
    m2 = re.search(r"\b([A-E])\b", cleaned)
    return m2.group(1) if m2 else cleaned[:1]


def _run_native_eval_backend(args: argparse.Namespace) -> Dict:
    from train_mllm_orthoevo import load_backbone_and_processor, resolve_image_token_id

    model, processor = load_backbone_and_processor(
        args.model_name_or_path, bf16=args.bf16, local_files_only=args.local_files_only
    )
    image_tid = resolve_image_token_id(model, processor)
    moe_modules: List = []
    moe_cfg: Dict = {}
    if args.adapter_path and args.adapter_path.lower() != "none":
        moe_modules, moe_cfg = load_orthoevo_adapter(model, args.adapter_path, target_stage=2)

    attach_modality_mask_hooks(model, image_tid)
    model.eval()
    device = next(model.parameters()).device

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    tok = getattr(processor, "tokenizer", processor)
    tokens_per_sec, diagnostics = _profile_model_throughput_and_diagnostics(
        model, tok, moe_modules, image_tid
    )
    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

    # 3. Optional lightweight HF datasets evaluation for POPE / MMStar if requested
    benchmarks: Dict[str, Optional[float]] = {}
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    is_qwen_vl = "qwen2-vl" in args.model_name_or_path.lower() or "qwen2_vl" in args.model_name_or_path.lower()
    limit = args.max_eval_samples or 100

    if "pope" in tasks or "mmstar" in tasks:
        try:
            from datasets import load_dataset
        except ImportError:
            load_dataset = None

        if load_dataset is not None:
            for task_name, hf_repo, hf_split in (
                ("pope", "lmms-lab/POPE", "test"),
                ("mmstar", "Lin-Chen/MMStar", "val"),
            ):
                if task_name not in tasks:
                    continue
                try:
                    ds = load_dataset(hf_repo, split=hf_split)
                    n_eval = min(len(ds), limit)
                    correct = 0
                    for idx in range(n_eval):
                        row = ds[idx]
                        img = row["image"].convert("RGB")
                        question = row["question"]
                        gt = str(row["answer"]).strip()
                        if is_qwen_vl and hasattr(processor, "apply_chat_template"):
                            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
                            prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                        else:
                            prompt_str = f"USER: <image>\n{question}\nASSISTANT:"
                        inp = processor(text=[prompt_str], images=[img], return_tensors="pt").to(device)
                        with torch.no_grad():
                            out_ids = model.generate(**inp, max_new_tokens=16, do_sample=False)
                        pred = tok.decode(out_ids[0][inp["input_ids"].size(1) :], skip_special_tokens=True).strip()
                        if task_name == "mmstar":
                            if _extract_choice_letter(pred) == _extract_choice_letter(gt):
                                correct += 1
                        else:
                            if gt.lower() in pred.lower().split()[:3] or pred.lower().startswith(gt.lower()):
                                correct += 1
                    benchmarks[TASK_TO_METRIC_TAG[task_name]] = round(100.0 * correct / max(1, n_eval), 2)
                except Exception as exc:
                    print(f"[Native Eval] Skipped {task_name}: {exc}")

    return {
        "backend": "native",
        "model_name_or_path": args.model_name_or_path,
        "adapter_path": args.adapter_path,
        "benchmarks": benchmarks,
        "diagnostics": diagnostics,
        "profiling": {
            "peak_vram_gb": peak_vram_gb,
            "tokens_per_sec": tokens_per_sec,
        },
        "moe_config": moe_cfg,
    }


def run_gpu_eval_mode(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("--mode gpu_eval requires a CUDA GPU.")

    out_dir = Path(args.eval_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_backend == "lmms_eval":
        metrics = _run_lmms_eval_backend(args)
    else:
        metrics = _run_native_eval_backend(args)

    out_path = out_dir / "eval_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    partial_path = out_dir / "eval_partial.json"
    if partial_path.exists():
        partial_path.unlink()
    print(f"Saved GPU evaluation metrics to {out_path}")


def run_profile_only_mode(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("--mode profile_only requires a CUDA GPU.")
    import transformers

    out_dir = Path(args.eval_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if args.bf16 else torch.float32
    tok = transformers.AutoTokenizer.from_pretrained(
        args.model_name_or_path, trust_remote_code=True, local_files_only=args.local_files_only
    )
    load_kwargs = {
        "torch_dtype": dtype,
        "local_files_only": args.local_files_only,
        "low_cpu_mem_usage": True,
    }
    lower = args.model_name_or_path.lower()
    if "qwen2-vl" in lower or "qwen2_vl" in lower:
        model = transformers.Qwen2VLForConditionalGeneration.from_pretrained(args.model_name_or_path, **load_kwargs)
    elif "llava" in lower:
        model = transformers.LlavaForConditionalGeneration.from_pretrained(args.model_name_or_path, **load_kwargs)
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path, trust_remote_code=True, **load_kwargs
        )

    torch.cuda.reset_peak_memory_stats()
    model = model.to("cuda:0")
    moe_modules: List = []
    has_adapter = bool(args.adapter_path and args.adapter_path.lower() != "none")
    if has_adapter:
        moe_modules, _ = load_orthoevo_adapter(model, args.adapter_path, target_stage=2)
    image_tid = _infer_image_token_id(model, tok)
    attach_modality_mask_hooks(model, image_tid)

    tokens_per_sec, diagnostics = _profile_model_throughput_and_diagnostics(
        model, tok, moe_modules, image_tid
    )
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    del model, moe_modules
    gc.collect()
    torch.cuda.empty_cache()

    eval_path = out_dir / "eval_metrics.json"
    if eval_path.exists():
        existing = json.loads(eval_path.read_text(encoding="utf-8"))
        prof = existing.setdefault("profiling", {})
        if "tokens_per_sec_uncached" not in prof and "tokens_per_sec" in prof:
            prof["tokens_per_sec_uncached"] = prof["tokens_per_sec"]
        prof["tokens_per_sec"] = tokens_per_sec
        if "peak_vram_gb" not in prof and peak_vram_gb > 0:
            prof["peak_vram_gb"] = peak_vram_gb
        eval_path.write_text(json.dumps(existing, indent=2, default=str), encoding="utf-8")
        print(
            f"[Profile Only] Updated {eval_path}: tokens_per_sec={tokens_per_sec} "
            f"(uncached={prof.get('tokens_per_sec_uncached')}, peak_vram_gb={prof.get('peak_vram_gb')})"
        )
    else:
        prof_path = out_dir / "profile_metrics.json"
        payload = {
            "model_name_or_path": args.model_name_or_path,
            "adapter_path": args.adapter_path,
            "diagnostics": diagnostics,
            "profiling": {
                "peak_vram_gb": peak_vram_gb,
                "tokens_per_sec": tokens_per_sec,
            },
        }
        prof_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print(f"[Profile Only] Saved profile metrics to {prof_path}: tokens_per_sec={tokens_per_sec}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analytical complexity profiler and MLLM GPU evaluation runner")
    p.add_argument("--mode", type=str, default="analytical", choices=["analytical", "gpu_eval", "profile_only"])
    p.add_argument("--num_vision_experts", type=int, default=4)
    p.add_argument("--num_text_experts", type=int, default=4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--adapter_path", type=str, default="none")
    p.add_argument("--eval_backend", type=str, default="lmms_eval", choices=["lmms_eval", "native"])
    p.add_argument("--lmms_model_type", type=str, default="qwen2_vl")
    p.add_argument(
        "--tasks",
        type=str,
        default="vqav2_val_lite,gqa_lite,textvqa_val_lite,pope,mme,scienceqa_img,mmstar",
    )
    p.add_argument("--num_gpus", type=int, default=1)
    p.add_argument("--eval_batch_size", type=int, default=1)
    p.add_argument("--max_pixels", type=int, default=401408)
    p.add_argument("--max_eval_samples", type=int, default=None)
    p.add_argument("--diag_batches", type=int, default=16)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--eval_output_dir", type=str, default="results/lmms_eval_out")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "analytical":
        run_analytical_mode(args)
    elif args.mode == "profile_only":
        run_profile_only_mode(args)
    else:
        run_gpu_eval_mode(args)
