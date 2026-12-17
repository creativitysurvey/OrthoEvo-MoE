import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy import stats


BACKBONE_MATCHERS = (
    ("qwen", "Qwen"),
    ("llava", "Llava"),
)

MODE_TO_MAIN_TAG = {
    "dense_base": "Dense",
    "dense_lora": "Lora",
    "static_moe_lora": "Static",
    "evomoe_lora": "Evomoe",
    "orthoevo_full": "Ours",
}

MODE_TO_ABL_TAG = {
    "dense_lora": "Lora",
    "static_moe_lora": "Static",
    "evomoe_lora": "Evomoe",
    "orthoevo_no_ortho": "NoOrtho",
    "orthoevo_hard_only": "HardOnly",
    "orthoevo_no_evo": "NoEvo",
    "orthoevo_full": "Full",
    "orthoevo_full_lam20": "LamTwo",
}

SIX_PCT_METRICS = ("Vqa", "Gqa", "Textvqa", "Pope", "Sqa", "Mmstar")
BENCHMARK_METRICS = ("Vqa", "Gqa", "Textvqa", "Pope", "Mme", "Sqa", "Mmb", "Mmstar", "AvgSix", "AvgSeven")
ABLATION_BENCH_METRICS = ("Vqa", "Gqa", "Textvqa", "Pope", "Mmstar")


def fmt_mean_std(vals: List[float], decimals: int = 2) -> str:
    arr = np.asarray(vals, dtype=float)
    mean = float(arr.mean())
    if len(arr) >= 2:
        std = float(arr.std(ddof=1))
        return f"{mean:.{decimals}f} \\ensuremath{{\\pm}} {std:.{decimals}f}"
    return f"{mean:.{decimals}f}"


def _load_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_run_dirs(mode_dir: Path) -> Dict[str, Path]:
    seed_dirs = sorted([d for d in mode_dir.glob("seed_*") if d.is_dir()])
    if seed_dirs:
        return {d.name: d for d in seed_dirs}
    if (mode_dir / "eval_metrics.json").exists() or (mode_dir / "train_metrics.json").exists():
        return {"seed_0": mode_dir}
    return {}


def _extract_run_record(run_dir: Path) -> Dict[str, float]:
    rec: Dict[str, float] = {}
    eval_data = _load_json(run_dir / "eval_metrics.json") or {}
    train_data = _load_json(run_dir / "train_metrics.json") or {}

    benchmarks = eval_data.get("benchmarks", {})
    for m_tag in BENCHMARK_METRICS:
        if m_tag in ("AvgSix", "AvgSeven"):
            continue
        val = benchmarks.get(m_tag)
        if isinstance(val, (int, float)):
            rec[m_tag] = float(val)

    if all(k in rec for k in SIX_PCT_METRICS):
        pct_sum = sum(rec[k] for k in SIX_PCT_METRICS)
        rec["AvgSix"] = pct_sum / 6.0
        if "Mme" in rec:
            rec["AvgSeven"] = (pct_sum + rec["Mme"] / 20.0) / 7.0

    diag = eval_data.get("diagnostics", {})
    t_sum = train_data.get("summary_metrics", {})

    hv = diag.get("H_v_norm", t_sum.get("final_H_v_norm"))
    ht = diag.get("H_t_norm", t_sum.get("final_H_t_norm"))
    lo = diag.get("l_ortho", t_sum.get("final_l_ortho"))
    erank = diag.get("effective_rank", t_sum.get("final_effective_rank"))
    if isinstance(hv, (int, float)) and hv > 0:
        rec["Hv"] = float(hv)
    if isinstance(ht, (int, float)) and ht > 0:
        rec["Ht"] = float(ht)
    if isinstance(lo, (int, float)):
        rec["Lortho"] = float(lo)
    if isinstance(erank, (int, float)) and erank > 0:
        rec["Erank"] = float(erank)

    prof = eval_data.get("profiling", {})
    e_vram = prof.get("peak_vram_gb")
    e_tps = prof.get("tokens_per_sec")
    t_vram = t_sum.get("peak_vram_gb")
    t_tps = t_sum.get("tokens_per_sec")

    if isinstance(t_vram, (int, float)) and t_vram > 0:
        rec["TrainVram"] = float(t_vram)

    if isinstance(e_vram, (int, float)) and e_vram > 0 and isinstance(e_tps, (int, float)) and e_tps > 0:
        rec["Vram"] = float(e_vram)
        rec["Tps"] = float(e_tps)
    elif isinstance(t_vram, (int, float)) and t_vram > 0 and isinstance(t_tps, (int, float)) and t_tps > 0:
        rec["Vram"] = float(t_vram)
        rec["Tps"] = float(t_tps)
    else:
        vram = e_vram if (isinstance(e_vram, (int, float)) and e_vram > 0) else t_vram
        tps = e_tps if (isinstance(e_tps, (int, float)) and e_tps > 0) else t_tps
        if isinstance(vram, (int, float)) and vram > 0:
            rec["Vram"] = float(vram)
        if isinstance(tps, (int, float)) and tps > 0:
            rec["Tps"] = float(tps)
    return rec


def aggregate_checkpoints(checkpoints_dir: Path) -> Dict:
    out: Dict = {
        "main_table": {},
        "ablation_table": {},
        "profiling": {},
        "main_diagnostics": {},
        "p_values": {},
    }
    if not checkpoints_dir.exists():
        return out

    seed_store: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for b_dir in sorted([p for p in checkpoints_dir.iterdir() if p.is_dir()]):
        b_lower = b_dir.name.lower()
        b_tag = next((tag for pat, tag in BACKBONE_MATCHERS if pat in b_lower), None)
        if b_tag is None:
            continue
        seed_store.setdefault(b_tag, {})

        for m_dir in sorted([p for p in b_dir.iterdir() if p.is_dir()]):
            run_dirs = _collect_run_dirs(m_dir)
            if not run_dirs:
                continue
            per_seed: Dict[str, Dict[str, float]] = {}
            for s_name, r_dir in run_dirs.items():
                rec = _extract_run_record(r_dir)
                if rec:
                    per_seed[s_name] = rec
            if per_seed:
                seed_store[b_tag][m_dir.name] = per_seed

    for b_tag, modes_dict in seed_store.items():
        out["main_table"].setdefault(b_tag, {})
        out["profiling"].setdefault(b_tag, {})
        out["main_diagnostics"].setdefault(b_tag, {})
        for mode_name, per_seed in modes_dict.items():
            main_tag = MODE_TO_MAIN_TAG.get(mode_name)
            if main_tag is None:
                continue
            out["main_table"][b_tag].setdefault(main_tag, {})
            for metric_tag in BENCHMARK_METRICS:
                vals = [s[metric_tag] for s in per_seed.values() if metric_tag in s]
                if vals:
                    dec = 1 if metric_tag == "Mme" else 2
                    out["main_table"][b_tag][main_tag][metric_tag] = fmt_mean_std(vals, decimals=dec)

            out["profiling"][b_tag].setdefault(main_tag, {})
            for prof_tag, dec in (("Vram", 2), ("TrainVram", 2), ("Tps", 1)):
                vals = [s[prof_tag] for s in per_seed.values() if prof_tag in s]
                if vals:
                    out["profiling"][b_tag][main_tag][prof_tag] = fmt_mean_std(vals, decimals=dec)

            if main_tag in ("Static", "Evomoe", "Ours"):
                out["main_diagnostics"][b_tag].setdefault(main_tag, {})
                for diag_tag, dec in (("Hv", 3), ("Ht", 3), ("Lortho", 4), ("Erank", 2)):
                    vals = [s[diag_tag] for s in per_seed.values() if diag_tag in s]
                    if vals:
                        out["main_diagnostics"][b_tag][main_tag][diag_tag] = f"{float(np.mean(vals)):.{dec}f}"

        # Paired t-tests: orthoevo_full vs baselines across matching seeds
        ours_seeds = modes_dict.get("orthoevo_full", {})
        if len(ours_seeds) >= 2:
            out["p_values"].setdefault(b_tag, {})
            for base_mode in ("dense_lora", "static_moe_lora", "evomoe_lora"):
                base_seeds = modes_dict.get(base_mode, {})
                common = sorted(set(ours_seeds.keys()) & set(base_seeds.keys()))
                if len(common) < 2:
                    continue
                p_map: Dict[str, float] = {}
                for metric_tag in BENCHMARK_METRICS:
                    a = [ours_seeds[s][metric_tag] for s in common if metric_tag in ours_seeds[s] and metric_tag in base_seeds[s]]
                    b = [base_seeds[s][metric_tag] for s in common if metric_tag in ours_seeds[s] and metric_tag in base_seeds[s]]
                    if len(a) >= 2:
                        _, p_val = stats.ttest_rel(a, b)
                        if not np.isnan(p_val):
                            p_map[metric_tag] = round(float(p_val), 6)
                if p_map:
                    out["p_values"][b_tag][f"orthoevo_full_vs_{base_mode}"] = p_map

    # Table IV ablation breakdown targets Qwen2-VL-2B by protocol (fallback to Llava if Qwen missing)
    abl_backbone = "Qwen" if "Qwen" in seed_store and seed_store["Qwen"] else ("Llava" if "Llava" in seed_store else None)
    if abl_backbone is not None:
        for mode_name, per_seed in seed_store[abl_backbone].items():
            abl_tag = MODE_TO_ABL_TAG.get(mode_name)
            if abl_tag is None:
                continue
            out["ablation_table"].setdefault(abl_tag, {})
            for metric_tag in ABLATION_BENCH_METRICS:
                vals = [s[metric_tag] for s in per_seed.values() if metric_tag in s]
                if vals:
                    out["ablation_table"][abl_tag][metric_tag] = fmt_mean_std(vals, decimals=2)
            if abl_tag != "Lora":
                for diag_tag, dec in (("Hv", 3), ("Ht", 3), ("Lortho", 4), ("Erank", 2)):
                    vals = [s[diag_tag] for s in per_seed.values() if diag_tag in s]
                    if vals:
                        out["ablation_table"][abl_tag][diag_tag] = f"{float(np.mean(vals)):.{dec}f}"

    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate multi-seed GPU training & eval metrics for LaTeX sync")
    p.add_argument("--checkpoints_dir", type=str, default="checkpoints")
    p.add_argument("--output_json", type=str, default="results/mllm_benchmarks.json")
    p.add_argument("--no_sync", action="store_true", help="Do not regenerate results_macros.tex")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    res = aggregate_checkpoints(Path(args.checkpoints_dir))
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote aggregated MLLM benchmark summary to {out_path}")

    if not args.no_sync:
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import sync_results_to_tex

        sync_results_to_tex.main()


if __name__ == "__main__":
    main()
