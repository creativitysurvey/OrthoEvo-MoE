import argparse
import io
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from orthoevo_moe import (
    ModalityMaskContext,
    collect_moe_losses,
    compute_model_ortho_loss,
    inject_orthoevo_lora_moe,
    save_orthoevo_adapter,
    set_moe_aux_grad_scale,
    set_moe_ortho_in_forward,
    set_moe_stage,
    step_progressive_evolution,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resize_image_if_needed(image, max_pixels: int):
    from PIL import Image

    w, h = image.size
    if max_pixels > 0 and w * h > max_pixels:
        scale = math.sqrt(float(max_pixels) / float(w * h))
        new_w = max(28, int(round(w * scale)))
        new_h = max(28, int(round(h * scale)))
        image = image.resize((new_w, new_h), resample=Image.BICUBIC)
    elif min(w, h) < 28:
        scale = 28.0 / float(max(1, min(w, h)))
        new_w = max(28, int(round(w * scale)))
        new_h = max(28, int(round(h * scale)))
        image = image.resize((new_w, new_h), resample=Image.BICUBIC)
    return image


def _decode_pil_image(raw_image):
    from PIL import Image

    if raw_image is None:
        return None
    if hasattr(raw_image, "convert"):
        return raw_image
    if isinstance(raw_image, dict):
        raw_bytes = raw_image.get("bytes")
        raw_path = raw_image.get("path")
        if raw_bytes is not None:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                return im.copy()
        if raw_path:
            with Image.open(raw_path) as im:
                return im.copy()
    return None


def _normalize_hf_row(row: Dict) -> Tuple[List[Dict[str, str]], Optional[object]]:
    """Normalize HF 'messages' or 'conversations' + 'images'/'image' schema into (convs, pil_image)."""
    if "images" in row and row["images"] is not None:
        imgs = row["images"]
        if isinstance(imgs, (list, tuple)):
            if len(imgs) > 1:
                return [], None
            raw_image = imgs[0] if len(imgs) == 1 else None
        else:
            raw_image = imgs
    else:
        raw_image = row.get("image")

    pil_image = _decode_pil_image(raw_image)
    if raw_image is not None and pil_image is None:
        return [], None

    convs: List[Dict[str, str]] = []
    if row.get("conversations"):
        for turn in row["conversations"]:
            role_raw = str(turn.get("from", turn.get("role", ""))).strip().lower()
            if role_raw in ("human", "user"):
                role = "human"
            elif role_raw in ("gpt", "assistant"):
                role = "gpt"
            else:
                continue
            val = str(turn.get("value", turn.get("content", ""))).replace("<image>", "").strip()
            convs.append({"from": role, "value": val})
    elif row.get("messages"):
        for msg in row["messages"]:
            role_raw = str(msg.get("role", msg.get("from", ""))).strip().lower()
            if role_raw in ("human", "user"):
                role = "human"
            elif role_raw in ("gpt", "assistant"):
                role = "gpt"
            else:
                continue
            content = msg.get("content", msg.get("value", ""))
            if isinstance(content, list):
                text_pieces = []
                for item in content:
                    if isinstance(item, dict) and item.get("type", "text") == "text":
                        txt = item.get("text")
                        if isinstance(txt, str) and txt.strip():
                            text_pieces.append(txt.strip())
                val = "\n".join(text_pieces)
            else:
                val = str(content)
            val = val.replace("<image>", "").strip()
            convs.append({"from": role, "value": val})

    has_human = any(c["from"] == "human" for c in convs)
    has_gpt = any(c["from"] == "gpt" and c["value"] for c in convs)
    if not (has_human and has_gpt):
        return [], None
    return convs, pil_image


def _format_conversations_text(
    convs: List[Dict],
    processor,
    is_qwen_vl: bool,
    has_image: bool,
    max_chars: int = 8192,
) -> str:
    # Keep at least the first user+assistant exchange, then stop adding new turns once max_chars is exceeded
    truncated_convs: List[Dict] = []
    char_count = 0
    has_assistant_turn = False
    for turn in convs:
        role_raw = str(turn.get("from", "")).lower()
        val = str(turn.get("value", "")).replace("<image>", "").strip()
        is_user = role_raw in ("human", "user")
        if is_user and has_assistant_turn and char_count >= max_chars:
            break
        truncated_convs.append({"from": "human" if is_user else "gpt", "value": val})
        char_count += len(val)
        if not is_user and val:
            has_assistant_turn = True

    image_inserted = False
    if is_qwen_vl and hasattr(processor, "apply_chat_template"):
        messages = []
        for turn in truncated_convs:
            val = turn["value"]
            if turn["from"] == "human":
                content = []
                if has_image and not image_inserted:
                    content.append({"type": "image"})
                    image_inserted = True
                if val or not content:
                    content.append({"type": "text", "text": val})
                messages.append({"role": "user", "content": content})
            else:
                messages.append({"role": "assistant", "content": [{"type": "text", "text": val}]})
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    prompt_parts: List[str] = []
    for turn in truncated_convs:
        val = turn["value"]
        if turn["from"] == "human":
            if has_image and not image_inserted:
                prompt_parts.append(f"USER: <image>\n{val}")
                image_inserted = True
            else:
                prompt_parts.append(f"USER: {val}")
        else:
            prompt_parts.append(f"ASSISTANT: {val}</s>")
    return " ".join(prompt_parts)


class LLaVAInstructionDataset(Dataset):
    """Dataset loader for local LLaVA-style multimodal instruction JSON files."""

    def __init__(
        self,
        json_path: str,
        image_root: str,
        processor,
        is_qwen_vl: bool = False,
        max_length: int = 1024,
        max_samples: Optional[int] = None,
        max_pixels: int = 401408,
        multimodal_only: bool = False,
        data_seed: int = 42,
    ):
        from PIL import Image

        self.Image = Image
        self.image_root = Path(image_root)
        self.processor = processor
        self.is_qwen_vl = is_qwen_vl
        self.max_length = max_length
        self.max_pixels = max_pixels

        with open(json_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        items = list(raw_data)
        random.Random(data_seed).shuffle(items)

        filtered = []
        skipped_missing = 0
        skipped_text_only = 0
        for item in items:
            img_rel = item.get("image")
            if img_rel is None:
                if multimodal_only:
                    skipped_text_only += 1
                    continue
            else:
                if not (self.image_root / img_rel).exists():
                    skipped_missing += 1
                    continue
            if not item.get("conversations"):
                continue
            filtered.append(item)
            if max_samples is not None and len(filtered) >= max_samples:
                break

        self.samples = filtered
        print(
            f"Loaded {len(self.samples)} instruction samples from {json_path} "
            f"(skipped_missing_img={skipped_missing}, skipped_text_only={skipped_text_only})."
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        item = self.samples[idx]
        image = None
        img_rel = item.get("image")
        if img_rel is not None:
            img_path = self.image_root / img_rel
            with self.Image.open(img_path) as im:
                image = _resize_image_if_needed(im.convert("RGB"), self.max_pixels)

        text = _format_conversations_text(
            item.get("conversations", []),
            processor=self.processor,
            is_qwen_vl=self.is_qwen_vl,
            has_image=(image is not None),
        )
        return {"text": text, "image": image}


class HFMultimodalInstructionDataset(Dataset):
    """Lazy HuggingFace Datasets loader for Parquet multimodal instruction datasets (embedded PIL images)."""

    def __init__(
        self,
        hf_dataset: str,
        hf_split: str,
        processor,
        hf_config: Optional[str] = None,
        is_qwen_vl: bool = False,
        max_length: int = 1024,
        max_samples: Optional[int] = None,
        max_pixels: int = 401408,
        multimodal_only: bool = False,
        data_seed: int = 42,
    ):
        from datasets import load_dataset

        self.processor = processor
        self.is_qwen_vl = is_qwen_vl
        self.max_length = max_length
        self.max_pixels = max_pixels
        self.multimodal_only = multimodal_only

        ds = load_dataset(hf_dataset, hf_config or None, split=hf_split)
        ds = ds.shuffle(seed=data_seed)
        if max_samples is not None and max_samples < len(ds):
            ds = ds.select(range(max_samples))
        self.ds = ds
        print(f"Loaded HuggingFace dataset {hf_dataset} ({hf_split}) with {len(self.ds)} samples.")

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> Dict:
        n = len(self.ds)
        max_retries = min(32, max(1, n))
        for offset in range(max_retries):
            cur_idx = (idx + offset) % n
            try:
                row = self.ds[cur_idx]
                convs, pil_image = _normalize_hf_row(row)
                if not convs:
                    continue
                if self.multimodal_only and pil_image is None:
                    continue
                if pil_image is not None:
                    pil_image = _resize_image_if_needed(pil_image.convert("RGB"), self.max_pixels)
                text = _format_conversations_text(
                    convs,
                    processor=self.processor,
                    is_qwen_vl=self.is_qwen_vl,
                    has_image=(pil_image is not None),
                )
                return {"text": text, "image": pil_image}
            except Exception:
                continue
        raise RuntimeError(f"Failed to load a valid multimodal sample from HF dataset after {max_retries} retries.")


def _find_subseq(seq: List[int], sub: List[int], start: int = 0) -> int:
    if not sub:
        return -1
    n = len(sub)
    limit = len(seq) - n + 1
    for i in range(start, limit):
        if seq[i : i + n] == sub:
            return i
    return -1


def _encode_delimiter_variants(tokenizer, delims: List[str]) -> List[List[int]]:
    """Collect deduplicated token ID sequences for delimiters across BPE and SentencePiece tokenizers."""
    candidates: List[List[int]] = []
    seen = set()

    def _add(ids: List[int]) -> None:
        if ids:
            key = tuple(ids)
            if key not in seen:
                seen.add(key)
                candidates.append(list(ids))

    for d in delims:
        _add(tokenizer.encode(d, add_special_tokens=False))
        if d and d[0].isspace():
            for ctx in ("x", "x?", "x."):
                p_ctx = tokenizer.encode(ctx, add_special_tokens=False)
                p_full = tokenizer.encode(ctx + d, add_special_tokens=False)
                if p_ctx and len(p_full) > len(p_ctx) and p_full[: len(p_ctx)] == p_ctx:
                    _add(p_full[len(p_ctx) :])

    candidates.sort(key=len, reverse=True)
    return candidates


def _mask_non_assistant_labels(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    tokenizer,
    is_qwen_vl: bool,
    image_token_id: int,
    pad_id: Optional[int],
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if tokenizer is None:
        return labels

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if is_qwen_vl:
        start_candidates = [tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)]
        end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        end_ids = {end_id} if isinstance(end_id, int) and end_id >= 0 else set()
        if isinstance(eos_id, int) and eos_id >= 0:
            end_ids.add(eos_id)
        user_candidates = [tokenizer.encode("<|im_start|>user", add_special_tokens=False)]
    else:
        start_candidates = _encode_delimiter_variants(tokenizer, [" ASSISTANT:", "\nASSISTANT:", "ASSISTANT:"])
        end_ids = {eos_id} if isinstance(eos_id, int) and eos_id >= 0 else set()
        user_candidates = _encode_delimiter_variants(tokenizer, [" USER:", "\nUSER:", "USER:"])
    start_candidates = [c for c in start_candidates if c]
    user_candidates = [c for c in user_candidates if c]

    for b in range(input_ids.size(0)):
        row = input_ids[b].tolist()
        attn_row = attention_mask[b].tolist() if attention_mask is not None else None
        mask_row = torch.full_like(labels[b], -100)
        matched_any = False
        pos = 0
        seq_len = len(row)

        while pos < seq_len:
            best_idx = -1
            best_len = 0
            for pat in start_candidates:
                idx = _find_subseq(row, pat, pos)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_idx = idx
                    best_len = len(pat)
            if best_idx == -1:
                break

            span_start = best_idx + best_len
            span_end = seq_len
            for k in range(span_start, seq_len):
                tok_k = row[k]
                if attn_row is not None:
                    if attn_row[k] == 0:
                        span_end = k
                        break
                elif pad_id is not None and tok_k == pad_id and tok_k not in end_ids:
                    span_end = k
                    break

                if tok_k in end_ids:
                    span_end = k + 1
                    break
                if any(row[k : k + len(up)] == up for up in user_candidates):
                    span_end = k
                    break

            if span_end > span_start:
                mask_row[span_start:span_end] = input_ids[b, span_start:span_end]
                matched_any = True
            pos = max(span_end, span_start + 1)

        if matched_any:
            labels[b] = mask_row

        if attention_mask is not None:
            labels[b, attention_mask[b] == 0] = -100
        elif pad_id is not None and pad_id not in end_ids:
            labels[b, input_ids[b] == pad_id] = -100
        labels[b, input_ids[b] == image_token_id] = -100

        # Safety fallback if truncation cut off assistant response completely
        if not (labels[b] != -100).any():
            fallback = input_ids[b].clone()
            if attention_mask is not None:
                fallback[attention_mask[b] == 0] = -100
            elif pad_id is not None and pad_id not in end_ids:
                fallback[fallback == pad_id] = -100
            fallback[input_ids[b] == image_token_id] = -100
            labels[b] = fallback

    return labels


def build_collate_fn(processor, image_token_id: int, max_length: int, is_qwen_vl: bool):
    tok = getattr(processor, "tokenizer", processor)
    pad_id = getattr(tok, "pad_token_id", None)

    def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        images = [b["image"] for b in batch]
        valid_images = [im for im in images if im is not None]

        # Avoid processor-side truncation so multimodal special-token counts never mismatch visual placeholders
        if valid_images:
            inputs = processor(
                text=texts,
                images=valid_images,
                return_tensors="pt",
                padding=True,
                truncation=False,
            )
        else:
            inputs = processor(
                text=texts,
                return_tensors="pt",
                padding=True,
                truncation=False,
            )

        input_ids = inputs["input_ids"]
        orig_bsz, orig_seq_len = input_ids.shape[:2]
        if max_length is not None and orig_seq_len > max_length:
            img_pos = input_ids == image_token_id
            if img_pos.any():
                last_img_pos = int(img_pos.nonzero(as_tuple=False)[:, 1].max().item())
                eff_len = min(orig_seq_len, max(max_length, last_img_pos + 16))
            else:
                eff_len = max_length
            skip_vision_keys = {"pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"}
            for k, v in list(inputs.items()):
                if (
                    k not in skip_vision_keys
                    and torch.is_tensor(v)
                    and v.dim() >= 2
                    and v.shape[0] == orig_bsz
                    and v.shape[1] == orig_seq_len
                ):
                    inputs[k] = v[:, :eff_len]
            input_ids = inputs["input_ids"]

        attention_mask = inputs.get("attention_mask")
        labels = input_ids.clone()
        if attention_mask is not None:
            labels[attention_mask == 0] = -100
        elif pad_id is not None:
            labels[labels == pad_id] = -100
        labels[input_ids == image_token_id] = -100

        labels = _mask_non_assistant_labels(
            input_ids=input_ids,
            labels=labels,
            tokenizer=tok,
            is_qwen_vl=is_qwen_vl,
            image_token_id=image_token_id,
            pad_id=pad_id,
            attention_mask=attention_mask,
        )

        # Modality convention: 0 = visual token, 1 = text token
        modality_mask = torch.where(
            input_ids == image_token_id,
            torch.zeros_like(input_ids, dtype=torch.long),
            torch.ones_like(input_ids, dtype=torch.long),
        )
        inputs["labels"] = labels
        inputs["modality_mask"] = modality_mask
        return inputs

    return collate


def resolve_ablation_config(args: argparse.Namespace) -> Dict:
    mode = args.ablation_mode
    if mode == "dense_lora":
        return dict(
            single_lora=True,
            num_vision_experts=1,
            num_text_experts=1,
            top_k=1,
            router_type="shared_linear",
            init_mode="static",
            lambda_ortho=0.0,
            alpha_aux=0.0,
            use_two_stage=False,
        )
    if mode == "static_moe_lora":
        return dict(
            single_lora=False,
            num_vision_experts=args.num_vision_experts,
            num_text_experts=args.num_text_experts,
            top_k=args.top_k,
            router_type="shared_linear",
            init_mode="static",
            lambda_ortho=0.0,
            alpha_aux=args.alpha_aux,
            use_two_stage=False,
        )
    if mode == "evomoe_lora":
        return dict(
            single_lora=False,
            num_vision_experts=args.num_vision_experts,
            num_text_experts=args.num_text_experts,
            top_k=args.top_k,
            router_type="dtr",
            init_mode="progressive",
            lambda_ortho=0.0,
            alpha_aux=args.alpha_aux,
            use_two_stage=True,
        )
    if mode == "orthoevo_no_ortho":
        return dict(
            single_lora=False,
            num_vision_experts=args.num_vision_experts,
            num_text_experts=args.num_text_experts,
            top_k=args.top_k,
            router_type="hybrid",
            init_mode="progressive",
            lambda_ortho=0.0,
            alpha_aux=args.alpha_aux,
            use_two_stage=True,
        )
    if mode == "orthoevo_hard_only":
        return dict(
            single_lora=False,
            num_vision_experts=args.num_vision_experts,
            num_text_experts=args.num_text_experts,
            top_k=args.top_k,
            router_type="hard_only",
            init_mode="progressive",
            lambda_ortho=args.lambda_ortho,
            alpha_aux=args.alpha_aux,
            use_two_stage=True,
        )
    if mode == "orthoevo_no_evo":
        return dict(
            single_lora=False,
            num_vision_experts=args.num_vision_experts,
            num_text_experts=args.num_text_experts,
            top_k=args.top_k,
            router_type="hybrid",
            init_mode="progressive",
            lambda_ortho=args.lambda_ortho,
            alpha_aux=args.alpha_aux,
            use_two_stage=False,
        )
    if mode == "orthoevo_full":
        return dict(
            single_lora=False,
            num_vision_experts=args.num_vision_experts,
            num_text_experts=args.num_text_experts,
            top_k=args.top_k,
            router_type="hybrid",
            init_mode="progressive",
            lambda_ortho=args.lambda_ortho,
            alpha_aux=args.alpha_aux,
            use_two_stage=True,
        )
    raise ValueError(f"Unsupported ablation_mode: {mode}")


def resolve_image_token_id(model, processor) -> int:
    for obj in (getattr(model, "config", None), processor):
        if obj is None:
            continue
        for attr in ("image_token_id", "image_token_index"):
            val = getattr(obj, attr, None)
            if isinstance(val, int):
                return val
    tok = getattr(processor, "tokenizer", processor)
    for token_str in ("<|image_pad|>", "<image>"):
        tid = tok.convert_tokens_to_ids(token_str)
        if isinstance(tid, int) and tid >= 0:
            return tid
    raise RuntimeError("Unable to infer image_token_id from model config or processor.")


def load_backbone_and_processor(
    model_name_or_path: str,
    bf16: bool,
    local_files_only: bool = False,
    max_pixels: int = 401408,
):
    from transformers import AutoModelForCausalLM, AutoProcessor

    dtype = torch.bfloat16 if bf16 else torch.float32
    processor = AutoProcessor.from_pretrained(
        model_name_or_path, trust_remote_code=True, local_files_only=local_files_only
    )
    tok = getattr(processor, "tokenizer", processor)
    if tok is not None:
        if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token", None) is not None:
            tok.pad_token = tok.eos_token
        if hasattr(tok, "padding_side"):
            tok.padding_side = "right"
        if hasattr(tok, "truncation_side"):
            tok.truncation_side = "right"
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_pixels"):
        processor.image_processor.max_pixels = max_pixels

    use_single_gpu = torch.cuda.is_available() and torch.cuda.device_count() == 1
    load_kwargs = {
        "torch_dtype": dtype,
        "local_files_only": local_files_only,
        "low_cpu_mem_usage": True,
    }
    if not use_single_gpu and torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"

    lower = model_name_or_path.lower()
    if "qwen2-vl" in lower or "qwen2_vl" in lower:
        from transformers import Qwen2VLForConditionalGeneration

        model = Qwen2VLForConditionalGeneration.from_pretrained(model_name_or_path, **load_kwargs)
    elif "llava" in lower:
        from transformers import LlavaForConditionalGeneration

        model = LlavaForConditionalGeneration.from_pretrained(model_name_or_path, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            **load_kwargs,
        )

    if use_single_gpu:
        model = model.to("cuda:0")

    if hasattr(model, "config"):
        model.config.use_cache = False
    return model, processor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real GPU training pipeline for OrthoEvo-LoRA-MoE MLLMs")
    p.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--dataset_path", type=str, default=None, help="Path to local LLaVA-format instruction JSON")
    p.add_argument("--image_root", type=str, default=None, help="Root directory containing local images")
    p.add_argument("--hf_dataset", type=str, default=None, help="HF dataset repo ID (e.g. HuggingFaceH4/llava-instruct-mix-vsft)")
    p.add_argument("--hf_split", type=str, default="train", help="HF dataset split")
    p.add_argument("--hf_config", type=str, default=None, help="Optional HF dataset config name")
    p.add_argument("--data_seed", type=int, default=42, help="Deterministic dataset shuffle/subsample seed across runs")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--output_dir", type=str, default="checkpoints/orthoevo_run")
    p.add_argument(
        "--ablation_mode",
        type=str,
        default="orthoevo_full",
        choices=[
            "dense_lora",
            "static_moe_lora",
            "evomoe_lora",
            "orthoevo_no_ortho",
            "orthoevo_hard_only",
            "orthoevo_no_evo",
            "orthoevo_full",
        ],
    )
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=32.0)
    p.add_argument("--num_vision_experts", type=int, default=4)
    p.add_argument("--num_text_experts", type=int, default=4)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--alpha_aux", type=float, default=0.01)
    p.add_argument(
        "--lambda_ortho",
        type=float,
        default=2.0,
        help="Depth-invariant per-layer orthogonal penalty weight applied to sum_l L_ortho^(l)",
    )
    p.add_argument("--beta_min", type=float, default=0.70)
    p.add_argument("--beta_max", type=float, default=0.89)
    p.add_argument("--evo_ratio", type=float, default=0.20, help="Fraction of steps in Stage 1 dual-seed evolution")
    p.add_argument("--target_modules", type=str, default="gate_proj,up_proj,down_proj")
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--max_pixels", type=int, default=401408)
    p.add_argument("--multimodal_only", action="store_true")
    p.add_argument("--skip_if_done", action="store_true")
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum_steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--grad_checkpointing", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.hf_dataset and (not args.dataset_path or not args.image_root):
        raise ValueError("Specify either --hf_dataset OR both --dataset_path and --image_root.")

    out_dir = Path(args.output_dir)
    if args.skip_if_done and (out_dir / "orthoevo_adapter.pt").exists() and (out_dir / "train_metrics.json").exists():
        print(f"Skipping completed training run at {out_dir}")
        return

    set_seed(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = resolve_ablation_config(args)
    model, processor = load_backbone_and_processor(
        args.model_name_or_path,
        bf16=args.bf16,
        local_files_only=args.local_files_only,
        max_pixels=args.max_pixels,
    )
    image_token_id = resolve_image_token_id(model, processor)
    is_qwen_vl = "qwen2-vl" in args.model_name_or_path.lower() or "qwen2_vl" in args.model_name_or_path.lower()

    target_tuple = tuple(t.strip() for t in args.target_modules.split(",") if t.strip())
    exclude_tuple = ("visual", "vision_tower", "vision_model", "multi_modal_projector", "mm_projector", "merger")
    init_stage = 1 if cfg["use_two_stage"] else 2

    moe_modules, param_summary = inject_orthoevo_lora_moe(
        model,
        target_module_names=target_tuple,
        exclude_module_names=exclude_tuple,
        single_lora=cfg["single_lora"],
        num_vision_experts=cfg["num_vision_experts"],
        num_text_experts=cfg["num_text_experts"],
        rank=args.rank,
        lora_alpha=args.lora_alpha,
        top_k=cfg["top_k"],
        router_type=cfg["router_type"],
        init_mode=cfg["init_mode"],
        beta_bounds=(args.beta_min, args.beta_max),
        stratified_beta=True,
        training_stage=init_stage,
    )
    if not cfg["single_lora"]:
        set_moe_ortho_in_forward(moe_modules, False)

    grad_ckpt_active = False
    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if not cfg["single_lora"] and cfg["alpha_aux"] > 0:
            set_moe_aux_grad_scale(
                moe_modules,
                cfg["alpha_aux"] / float(max(1, len(moe_modules)) * args.grad_accum_steps),
            )
        grad_ckpt_active = True

    if args.hf_dataset:
        dataset = HFMultimodalInstructionDataset(
            hf_dataset=args.hf_dataset,
            hf_split=args.hf_split,
            processor=processor,
            hf_config=args.hf_config,
            is_qwen_vl=is_qwen_vl,
            max_length=args.max_length,
            max_samples=args.max_samples,
            max_pixels=args.max_pixels,
            multimodal_only=args.multimodal_only,
            data_seed=args.data_seed,
        )
        dataset_source = f"hf:{args.hf_dataset}:{args.hf_split}"
    else:
        dataset = LLaVAInstructionDataset(
            args.dataset_path,
            args.image_root,
            processor,
            is_qwen_vl=is_qwen_vl,
            max_length=args.max_length,
            max_samples=args.max_samples,
            max_pixels=args.max_pixels,
            multimodal_only=args.multimodal_only,
            data_seed=args.data_seed,
        )
        dataset_source = str(args.dataset_path)

    use_cuda = torch.cuda.is_available()
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=build_collate_fn(processor, image_token_id, args.max_length, is_qwen_vl=is_qwen_vl),
        num_workers=args.num_workers if use_cuda else 0,
        pin_memory=use_cuda,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    raw_opt_steps = max(1, (len(loader) * args.epochs + args.grad_accum_steps - 1) // args.grad_accum_steps)
    total_opt_steps = min(raw_opt_steps, args.max_steps) if args.max_steps is not None else raw_opt_steps
    warmup_steps = int(total_opt_steps * args.warmup_ratio)
    evo_steps = int(total_opt_steps * args.evo_ratio) if cfg["use_two_stage"] else 0

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    device = next(model.parameters()).device
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    opt_step = 0
    total_tokens = 0
    pending_micro = 0
    t_start = time.time()
    history: List[Dict] = []

    def _finish_opt_step(loss_task_val: float, moe_scalars: Dict[str, float]) -> None:
        nonlocal opt_step
        next_step = opt_step + 1
        should_log = (next_step % args.log_every == 0) or (next_step == total_opt_steps)
        if not cfg["single_lora"]:
            if cfg["lambda_ortho"] > 0:
                ortho_stats = compute_model_ortho_loss(moe_modules, include_diagnostics=False)
                (cfg["lambda_ortho"] * ortho_stats["l_ortho_sum"]).backward()
                moe_scalars["l_ortho"] = float(ortho_stats["l_ortho"].detach().item())
            elif should_log:
                with torch.no_grad():
                    ortho_stats = compute_model_ortho_loss(moe_modules, include_diagnostics=False)
                    moe_scalars["l_ortho"] = float(ortho_stats["l_ortho"].item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        if cfg["use_two_stage"] and opt_step < evo_steps:
            step_progressive_evolution(moe_modules)
        opt_step += 1

        if should_log:
            elapsed = time.time() - t_start
            peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if use_cuda else 0.0
            rec = {
                "step": opt_step,
                "stage": getattr(moe_modules[0], "training_stage", 2),
                "loss_task": round(loss_task_val, 4),
                "l_aux": round(moe_scalars.get("l_aux", 0.0), 4),
                "l_ortho": round(moe_scalars.get("l_ortho", 0.0), 5),
                "H_v_norm": round(moe_scalars.get("H_v_norm", 0.0), 4),
                "H_t_norm": round(moe_scalars.get("H_t_norm", 0.0), 4),
                "effective_rank": round(moe_scalars.get("effective_rank", 0.0), 2),
                "peak_vram_gb": round(peak_vram_gb, 2),
                "tokens_per_sec": round(total_tokens / max(elapsed, 1e-6), 1),
            }
            history.append(rec)
            print(json.dumps(rec))

    optimizer.zero_grad()
    last_loss_task = 0.0
    last_moe_scalars: Optional[Dict[str, float]] = None
    for _epoch in range(args.epochs):
        for batch in loader:
            if opt_step >= total_opt_steps:
                break
            if cfg["use_two_stage"] and opt_step == evo_steps:
                set_moe_stage(moe_modules, 2)

            modality_mask = batch.pop("modality_mask").to(device)
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            total_tokens += int(batch["input_ids"].numel())

            with ModalityMaskContext.use(modality_mask):
                outputs = model(**batch)
                loss_task = outputs.loss

                moe_stats = collect_moe_losses(moe_modules)
                loss_total = loss_task
                if (not grad_ckpt_active) and moe_stats["l_aux"].requires_grad and cfg["alpha_aux"] > 0:
                    loss_total = loss_total + cfg["alpha_aux"] * moe_stats["l_aux"].to(loss_task.device)

                (loss_total / args.grad_accum_steps).backward()
            pending_micro += 1
            last_loss_task = float(loss_task.detach().item())
            last_moe_scalars = {k: float(v.detach().item()) for k, v in moe_stats.items()}

            if pending_micro == args.grad_accum_steps:
                _finish_opt_step(last_loss_task, last_moe_scalars)
                pending_micro = 0
                if opt_step >= total_opt_steps:
                    break

        if opt_step >= total_opt_steps:
            break

    if pending_micro > 0 and opt_step < total_opt_steps and last_moe_scalars is not None:
        _finish_opt_step(last_loss_task, last_moe_scalars)

    moe_config = {
        "base_model_name": args.model_name_or_path,
        "ablation_mode": args.ablation_mode,
        "target_module_names": list(target_tuple),
        "exclude_module_names": list(exclude_tuple),
        "single_lora": cfg["single_lora"],
        "num_vision_experts": cfg["num_vision_experts"],
        "num_text_experts": cfg["num_text_experts"],
        "rank": args.rank,
        "lora_alpha": args.lora_alpha,
        "top_k": cfg["top_k"],
        "router_type": cfg["router_type"],
        "init_mode": cfg["init_mode"],
        "beta_bounds": [args.beta_min, args.beta_max],
        "stratified_beta": True,
    }
    save_orthoevo_adapter(model, moe_config, out_dir / "orthoevo_adapter.pt")

    last_rec = history[-1] if history else {}
    final_effective_rank = last_rec.get("effective_rank", 0.0)
    final_l_ortho = last_rec.get("l_ortho", 0.0)
    if not cfg["single_lora"]:
        with torch.no_grad():
            final_ortho_stats = compute_model_ortho_loss(moe_modules, include_diagnostics=True)
        final_effective_rank = round(float(final_ortho_stats["effective_rank"].item()), 2)
        final_l_ortho = round(float(final_ortho_stats["l_ortho"].item()), 5)

    wall_s = max(time.time() - t_start, 1e-6)
    meta = {
        "args": vars(args),
        "dataset_source": dataset_source,
        "num_train_samples": len(dataset),
        "ablation_cfg": cfg,
        "moe_config": moe_config,
        "ortho_loss_reduction": "layer_sum",
        "param_summary": param_summary,
        "summary_metrics": {
            "final_loss_task": last_rec.get("loss_task"),
            "final_l_ortho": final_l_ortho,
            "final_H_v_norm": last_rec.get("H_v_norm"),
            "final_H_t_norm": last_rec.get("H_t_norm"),
            "final_effective_rank": final_effective_rank,
            "peak_vram_gb": last_rec.get("peak_vram_gb", 0.0),
            "tokens_per_sec": round(total_tokens / wall_s, 1),
        },
        "history": history,
        "total_wall_seconds": round(wall_s, 2),
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved OrthoEvo-LoRA-MoE adapter and metrics to {out_dir}")


if __name__ == "__main__":
    main()
