#!/usr/bin/env python
"""
Train Qwen3-VL-Embedding (LoRA / contrastive) on CoT0412-style JSON exports
with multi-positive InfoNCE.

Default query:
  query <- stage2_generated_description

Default positives:
  positives <- gt_predicates

Supported JSON format:
  {
    "summary": {...},
    "results": [
      {
        "image_id": ...,
        "stage2_generated_description": "...",
        "gt_predicates": ["on", "wearing", ...]
      },
      ...
    ]
  }

Behavior:
  - supports multiple positives per query
  - removes duplicated positives inside each sample
  - normalizes positive weights in multi-positive InfoNCE
  - deduplicates label texts across the batch before encoding

Loss modes (--loss_type):
  - multipos_infonce (default): multi-positive InfoNCE on unique batch labels
  - mix: L = L_ce + λ L_con — weighted CE (freq^-β, label smoothing) over a
    candidate predicate set (batch union + uniform vocab samples), plus InfoNCE
    with one random positive per sample and negatives from other samples'
    positives + uniform sampled predicates
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

# Local backend: fork of train_cot.py (train_cot.py left unchanged for other scripts)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import train_cot_multipos as tc  # noqa: E402


DEFAULT_OUTPUT_DIR = (
    "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/train_embedding/predcls/qwen3vl-4b_model_supervised_cot0412_50k_meanP"
)

DEFAULT_LORA_ADAPTER_PATH = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/train_embedding/predcls/qwen3vl-4b_model_unsupervised_stage1_cot0412_50k_swiftP/best_model_eval"

DEFAULT_TRAIN_JSON_PATH = (
    "/public/home/wangby2025/plusLab/data/vg/predcls/cot0412-0416/predcls_stage2_sampled.json"
)

DEFAULT_VAL_JSON_PATH = (
    "/public/home/wangby2025/plusLab/data/vg/predcls/cot0412-0416/val_base_gt_pairs.json"
)

# Multi-positive contrastive training is usually a bit less stable than the
# single-positive setup, so the defaults below trade some speed for stability.
# Effective global train batch size with 4 GPUs is:
#   per_device_train_batch_size * gradient_accumulation_steps * world_size
# With the defaults below on 4xA40 this is 8 * 2 * 4 = 64.
DEFAULT_TEMPERATURE = 0.1
DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE = 32
DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE = 32
DEFAULT_GRADIENT_ACCUMULATION_STEPS = 2
DEFAULT_NUM_TRAIN_EPOCHS = 3
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_WARMUP_RATIO = 0.1
DEFAULT_MAX_GRAD_NORM = 1.0
DEFAULT_EVAL_STEPS = 500
DEFAULT_SAVE_STEPS = 500


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _normalize_positive_labels(value: Any) -> List[str]:
    if value is None:
        return []

    if isinstance(value, str):
        candidates: Sequence[Any] = [value]
    elif isinstance(value, (list, tuple, set)):
        candidates = list(value)
    else:
        candidates = [value]

    normalized: List[str] = []
    seen = set()
    for candidate in candidates:
        text = _normalize_text(candidate)
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return normalized


def load_predicate_vocab_freq(
    json_path: str,
    label_key: str = "gt_predicates",
    results_key: str = "results",
) -> Tuple[List[str], torch.Tensor]:
    """
    Build sorted predicate vocabulary and occurrence counts from a CoT0412-style JSON.
    Used for mix-loss class-frequency weights (w_i ∝ freq_i^{-β}).
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    raw_samples = data if isinstance(data, list) else data.get(results_key, [])
    ctr: Counter[str] = Counter()
    for sample in raw_samples:
        raw = sample.get(label_key, [])
        for lab in _normalize_positive_labels(raw):
            ctr[lab] += 1

    if not ctr:
        raise ValueError(f"No predicate labels found under '{label_key}' in {json_path}")

    sorted_items = sorted(ctr.items(), key=lambda x: x[0])
    vocab = [t for t, _ in sorted_items]
    freq = torch.tensor([c for _, c in sorted_items], dtype=torch.float32)
    return vocab, freq


class MultiPositiveInfoNCELoss(nn.Module):
    """
    Multi-positive InfoNCE with normalized positive weights.

    For each query i, all labels marked in positive_mask[i] are positives.
    The positive contribution is normalized by the number of positives so that
    samples with more ground-truth predicates do not dominate the loss.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        query_embeddings: torch.Tensor,
        label_embeddings: torch.Tensor,
        positive_mask: torch.Tensor,
        temperature: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if positive_mask.ndim != 2:
            raise ValueError(
                f"positive_mask must be 2D, got shape={tuple(positive_mask.shape)}"
            )

        query_embeddings = F.normalize(query_embeddings, p=2, dim=-1)
        label_embeddings = F.normalize(label_embeddings, p=2, dim=-1)

        tau = temperature if temperature is not None else self.temperature
        similarity_matrix = torch.matmul(query_embeddings, label_embeddings.t()) / tau
        log_probs = F.log_softmax(similarity_matrix, dim=1)

        positive_mask = positive_mask.float()
        positive_counts = positive_mask.sum(dim=1)
        if torch.any(positive_counts <= 0):
            raise ValueError("Each query must have at least one positive label")

        normalized_positive_mask = positive_mask / positive_counts.unsqueeze(1)
        loss = -(normalized_positive_mask * log_probs).sum(dim=1).mean()
        return loss


class CoT0412MultiPositiveDataset(Dataset):
    """
    Dataset for CoT0412-style JSON with one query and multiple GT predicates.
    """

    def __init__(
        self,
        json_path: str,
        use_image: bool = False,
        image_dir: Optional[str] = None,
        query_key: str = "stage2_generated_description",
        label_key: str = "gt_predicates",
        results_key: str = "results",
    ):
        with open(json_path, "r") as f:
            data = json.load(f)

        raw_samples = data if isinstance(data, list) else data.get(results_key, [])

        self.samples: List[Dict[str, Any]] = []
        filtered_count = 0
        duplicate_positive_count = 0
        total_positive_count = 0

        for sample in raw_samples:
            query = _normalize_text(sample.get(query_key, ""))
            raw_positive_value = sample.get(label_key, [])

            raw_positive_count = 0
            if isinstance(raw_positive_value, str):
                raw_positive_count = 1 if raw_positive_value.strip() else 0
            elif isinstance(raw_positive_value, (list, tuple, set)):
                raw_positive_count = sum(1 for item in raw_positive_value if _normalize_text(item))
            elif raw_positive_value is not None:
                raw_positive_count = 1

            positive_labels = _normalize_positive_labels(raw_positive_value)

            if query and positive_labels:
                sample_copy = dict(sample)
                sample_copy["_query_text"] = query
                sample_copy["_positive_labels"] = positive_labels
                self.samples.append(sample_copy)
                total_positive_count += len(positive_labels)
                duplicate_positive_count += max(raw_positive_count - len(positive_labels), 0)
            else:
                filtered_count += 1

        self.use_image = use_image
        self.image_dir = image_dir

        print(f"Loaded {len(raw_samples)} rows from {json_path}")
        if filtered_count > 0:
            print(f"Filtered out {filtered_count} samples with empty query or positives")
        if duplicate_positive_count > 0:
            print(f"Removed {duplicate_positive_count} duplicated positives inside samples")
        print(
            f"Using {len(self.samples)} valid samples; "
            f"avg unique positives/sample = "
            f"{(total_positive_count / len(self.samples)) if self.samples else 0.0:.2f}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_image_path(self, sample: Dict[str, Any]) -> Optional[str]:
        if not self.use_image or not self.image_dir:
            return None

        image_id = sample.get("image_id", "")
        if image_id == "":
            return None

        possible_extensions = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
        for ext in possible_extensions:
            image_path = os.path.join(self.image_dir, f"{image_id}{ext}")
            if os.path.exists(image_path):
                return image_path
        return None

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        query_text = sample["_query_text"]
        positive_labels = sample["_positive_labels"]
        if not query_text or not positive_labels:
            raise ValueError(f"Missing query or positives for sample index {idx}")

        query_image = self._resolve_image_path(sample)
        return {
            "query_text": query_text,
            "label_text": list(positive_labels),
            "query_image": query_image,
            # Label side stays text-only so repeated predicates can be shared across the batch.
            "label_image": None,
        }


def multi_positive_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "query_text": [item["query_text"] for item in batch],
        "label_text": [item["label_text"] for item in batch],
        "query_image": [item["query_image"] for item in batch],
        "label_image": [item["label_image"] for item in batch],
    }


class MultiPositiveQwen3VLEmbeddingModelWithLoRA(tc.Qwen3VLEmbeddingModelWithLoRA):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fn = MultiPositiveInfoNCELoss(temperature=self.temperature)

    def forward(
        self,
        query_texts: List[str],
        label_texts: List[List[str]],
        query_images: Optional[List[Optional[str]]] = None,
        label_images: Optional[List[Any]] = None,
    ) -> Dict[str, torch.Tensor]:
        del label_images

        if len(query_texts) != len(label_texts):
            raise ValueError(
                f"Mismatched batch sizes: len(query_texts)={len(query_texts)} "
                f"vs len(label_texts)={len(label_texts)}"
            )

        query_embeddings = self.encode_text(query_texts, query_images)

        unique_label_texts: List[str] = []
        label_to_idx: Dict[str, int] = {}
        positive_rows: List[List[int]] = []

        for positives in label_texts:
            deduped = _normalize_positive_labels(positives)
            if not deduped:
                raise ValueError("Encountered a batch item with no positive labels")

            row_indices: List[int] = []
            for label in deduped:
                label_idx = label_to_idx.get(label)
                if label_idx is None:
                    label_idx = len(unique_label_texts)
                    label_to_idx[label] = label_idx
                    unique_label_texts.append(label)
                row_indices.append(label_idx)
            positive_rows.append(row_indices)

        label_embeddings = self.encode_text(unique_label_texts, images=None)

        positive_mask = torch.zeros(
            (len(query_texts), len(unique_label_texts)),
            dtype=label_embeddings.dtype,
            device=label_embeddings.device,
        )
        for row_idx, label_indices in enumerate(positive_rows):
            positive_mask[row_idx, label_indices] = 1.0

        loss = self.loss_fn(
            query_embeddings,
            label_embeddings,
            positive_mask,
            temperature=self.temperature,
        )
        return {
            "loss": loss,
            "query_emb": query_embeddings,
            "label_emb": label_embeddings,
            "positive_mask": positive_mask,
        }


class MultiPositiveMixQwen3VLEmbeddingModelWithLoRA(tc.Qwen3VLEmbeddingModelWithLoRA):
    """
    Mix loss: L = L_ce + λ L_con.

    L_con: InfoNCE with one random positive predicate per sample; negatives are other
    samples' random positives (batch) plus uniformly sampled vocabulary predicates.

    L_ce: For each GT predicate, cross-entropy over a candidate set (batch predicate
    union + extra random vocab predicates) with logits sim(z, p_i)/τ_ce, class weights
    freq^{-β}, and label smoothing.
    """

    def __init__(
        self,
        model_path: str,
        predicate_vocab: List[str],
        predicate_freq: torch.Tensor,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        lora_target_modules: Optional[List[str]] = None,
        use_image: bool = False,
        temperature: float = 0.07,
        pooling: str = "mean",
        lora_adapter_path: Optional[str] = None,
        use_lora: bool = True,
        tau_con: float = 0.1,
        tau_ce: float = 0.2,
        mix_lambda: float = 0.4,
        beta_freq: float = 0.3,
        label_smoothing: float = 0.1,
        num_uniform_neg: int = 64,
        num_ce_extra: int = 128,
    ):
        super().__init__(
            model_path=model_path,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target_modules=lora_target_modules,
            use_image=use_image,
            temperature=temperature,
            pooling=pooling,
            lora_adapter_path=lora_adapter_path,
            use_lora=use_lora,
        )
        self.predicate_vocab = list(predicate_vocab)
        self._vocab_to_idx: Dict[str, int] = {s: i for i, s in enumerate(self.predicate_vocab)}
        self.register_buffer("predicate_freq", predicate_freq.float(), persistent=False)
        self.tau_con = tau_con
        self.tau_ce = tau_ce
        self.mix_lambda = mix_lambda
        self.beta_freq = beta_freq
        self.label_smoothing = label_smoothing
        self.num_uniform_neg = num_uniform_neg
        self.num_ce_extra = num_ce_extra

    def forward(
        self,
        query_texts: List[str],
        label_texts: List[List[str]],
        query_images: Optional[List[Optional[str]]] = None,
        label_images: Optional[List[Any]] = None,
    ) -> Dict[str, torch.Tensor]:
        del label_images

        if len(query_texts) != len(label_texts):
            raise ValueError(
                f"Mismatched batch sizes: len(query_texts)={len(query_texts)} "
                f"vs len(label_texts)={len(label_texts)}"
            )
        if not self.predicate_vocab:
            raise ValueError("mix loss requires a non-empty predicate_vocab")

        z = self.encode_text(query_texts, query_images)
        z = F.normalize(z, p=2, dim=-1)
        B = z.size(0)
        device = z.device
        dtype = z.dtype

        # # UPDATED: frequency-aware sampling probabilities (same device as predicate_freq buffer)
        probs = self.predicate_freq / self.predicate_freq.sum()

        # L_con: multi-positive InfoNCE (normalized mask) over unique batch GT predicates + extra negs
        pos_union: List[str] = []
        seen_pos: Set[str] = set()
        for positives in label_texts:
            for t in _normalize_positive_labels(positives):
                if t not in seen_pos:
                    seen_pos.add(t)
                    pos_union.append(t)

        # # NEW: contrastive negatives via torch.multinomial(probs, ...) instead of uniform random
        indices_con = torch.multinomial(
            probs,
            num_samples=self.num_uniform_neg,
            replacement=True,
        )
        uni_strs_con = [self.predicate_vocab[i] for i in indices_con.tolist()]
        con_label_list = list(dict.fromkeys(pos_union + uni_strs_con))

        emb_con = self.encode_text(con_label_list, None)
        emb_con = F.normalize(emb_con, p=2, dim=-1)
        u_con = emb_con.size(0)
        con_to_idx = {s: i for i, s in enumerate(con_label_list)}

        positive_mask_con = torch.zeros(B, u_con, device=device, dtype=z.dtype)
        for b, positives in enumerate(label_texts):
            for t in _normalize_positive_labels(positives):
                if t in con_to_idx:
                    positive_mask_con[b, con_to_idx[t]] = 1.0

        if torch.any(positive_mask_con.sum(dim=1) <= 0):
            raise ValueError("Each query must have at least one positive label in L_con")

        # # UPDATED: τ_con only in contrastive branch
        sim_con = torch.matmul(z, emb_con.t()) / self.tau_con
        log_probs_con = F.log_softmax(sim_con, dim=1)
        pos_counts_con = positive_mask_con.sum(dim=1, keepdim=True).clamp(min=1e-9)
        normalized_mask_con = positive_mask_con / pos_counts_con
        l_con = -(normalized_mask_con * log_probs_con).sum(dim=1).mean()

        # L_ce: soft multi-label CE over candidate predicates
        batch_union: List[str] = []
        seen_union: Set[str] = set()
        for positives in label_texts:
            for t in _normalize_positive_labels(positives):
                if t not in seen_union:
                    seen_union.add(t)
                    batch_union.append(t)

        # # NEW: CE extra negatives via frequency-aware sampling (same probs)
        indices_ce = torch.multinomial(
            probs,
            num_samples=self.num_ce_extra,
            replacement=True,
        )
        extra = [self.predicate_vocab[i] for i in indices_ce.tolist()]
        cand_list = list(dict.fromkeys(batch_union + extra))

        emb_cand = self.encode_text(cand_list, None)
        emb_cand = F.normalize(emb_cand, p=2, dim=-1)
        K = len(cand_list)

        # # UPDATED: τ_ce only in CE branch (default 0.2 via self.tau_ce)
        logits_ce = torch.matmul(z, emb_cand.t()) / self.tau_ce
        log_probs_ce = F.log_softmax(logits_ce, dim=1)

        cand_to_col = {s: i for i, s in enumerate(cand_list)}
        freq = self.predicate_freq.clamp(min=1.0)
        ce_w = torch.ones(K, device=device, dtype=dtype)
        for i, s in enumerate(cand_list):
            if s in self._vocab_to_idx:
                vi = self._vocab_to_idx[s]
                ce_w[i] = freq[vi].pow(-self.beta_freq)
        ce_w = ce_w.to(dtype=logits_ce.dtype)
        # # NEW: normalize class weights for stable loss scale across batches
        ce_w = ce_w / ce_w.mean()

        target = torch.zeros(B, K, device=device, dtype=dtype)
        for b in range(B):
            gts = _normalize_positive_labels(label_texts[b])
            idxs = list(
                dict.fromkeys([cand_to_col[g] for g in gts if g in cand_to_col])
            )
            if not idxs:
                raise ValueError("mix CE: no GT label in candidate set for a sample")
            inv_p = 1.0 / float(len(idxs))
            for j in idxs:
                target[b, j] = inv_p

        eps = self.label_smoothing
        target = (1.0 - eps) * target + eps / float(K)

        l_ce = -(ce_w.unsqueeze(0) * target * log_probs_ce).sum(dim=1).mean()

        loss = l_ce + self.mix_lambda * l_con

        return {
            "loss": loss,
            "l_ce": l_ce.detach(),
            "l_con": l_con.detach(),
            "query_emb": z,
            "label_emb": emb_cand,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Contrastive LoRA training on CoT0412 JSON (multi-positive InfoNCE or mix loss)"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/Qwen3-VL-Embedding-2B",
        help="Base Qwen3-VL-Embedding model directory",
    )
    parser.add_argument(
        "--train_json_path",
        type=str,
        default=DEFAULT_TRAIN_JSON_PATH,
        help="Training JSON (with results[] or top-level list)",
    )
    parser.add_argument(
        "--val_json_path",
        type=str,
        default=DEFAULT_VAL_JSON_PATH,
        help=(
            "Validation JSON (same schema as train). Pass '' to skip validation. "
            f"(default: {DEFAULT_VAL_JSON_PATH})"
        ),
    )
    parser.add_argument("--query_key", type=str, default="stage2_generated_description")
    parser.add_argument("--label_key", type=str, default="gt_predicates")
    parser.add_argument("--results_key", type=str, default="results")
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--use_image", action="store_true", default=False)

    parser.add_argument(
        "--lora_adapter_path",
        type=str,
        default="",
        help=(
            "PEFT adapter dir to load and continue training. "
            "Pass empty string '' to train a new LoRA from scratch. "
            f"(default: {DEFAULT_LORA_ADAPTER_PATH})"
        ),
    )
    parser.add_argument(
        "--no_lora",
        action="store_true",
        help="Full fine-tune the base model (no PEFT LoRA); contrastive loss still uses encode_text. "
        "Implies ignoring --lora_adapter_path.",
    )
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--lora_target_modules", type=str, default=None)

    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Where to save best_model/, final/, etc. (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument(
        "--loss_type",
        type=str,
        default="multipos_infonce",
        choices=["multipos_infonce", "mix"],
        help="multipos_infonce: multi-positive InfoNCE only; mix: L_ce + λ L_con (weighted CE + InfoNCE)",
    )
    parser.add_argument(
        "--tau_con",
        type=float,
        default=0.1,
        help="Mix loss: contrastive-only temperature τ_con (default 0.1)",
    )
    parser.add_argument(
        "--tau_ce",
        type=float,
        default=0.3,
        help="Mix loss: CE-only logits temperature τ_ce (default 0.3)",
    )
    parser.add_argument(
        "--mix_lambda",
        type=float,
        default=0.3,
        help="Mix loss: λ in L = L_ce + λ L_con (default 0.3)",
    )
    parser.add_argument(
        "--beta_freq",
        type=float,
        default=0.5,
        help="Mix loss: CE class weight w_i ∝ freq_i^{-β} (default 0.5)",
    )
    parser.add_argument(
        "--mix_label_smoothing",
        type=float,
        default=0.1,
        help="Mix loss: CE label smoothing ε (default 0.1)",
    )
    parser.add_argument(
        "--num_uniform_neg",
        type=int,
        default=64,
        help="Mix loss: number of frequency-sampled vocabulary negatives for L_con",
    )
    parser.add_argument(
        "--num_ce_extra",
        type=int,
        default=128,
        help="Mix loss: extra frequency-sampled vocabulary predicates in CE candidate set",
    )
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "last", "swift"])
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE,
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE,
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=DEFAULT_GRADIENT_ACCUMULATION_STEPS,
    )
    parser.add_argument("--num_train_epochs", type=int, default=DEFAULT_NUM_TRAIN_EPOCHS)
    parser.add_argument("--learning_rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--warmup_ratio", type=float, default=DEFAULT_WARMUP_RATIO)
    parser.add_argument("--max_grad_norm", type=float, default=DEFAULT_MAX_GRAD_NORM)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_steps", type=int, default=DEFAULT_EVAL_STEPS)
    parser.add_argument("--save_steps", type=int, default=DEFAULT_SAVE_STEPS)
    parser.add_argument(
        "--save_every_epoch",
        action="store_true",
        help="Save checkpoint-epoch{N} at the end of every epoch (under output_dir).",
    )
    parser.add_argument(
        "--save_best_eval_step_checkpoint",
        action="store_true",
        help="When val improves (eval_steps or epoch-end), also save checkpoint-best_eval-step{global_step}.",
    )

    parser.add_argument(
        "--no_wandb",
        action="store_true",
        default=False,
        help="Disable Weights & Biases (wandb is on by default for this script).",
    )
    parser.add_argument("--wandb_project", type=str, default="qwen3vl_cot0412_multipos_lora")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default="offline",
        choices=["online", "offline", "disabled"],
    )

    parser.add_argument("--use_ddp", action="store_true")
    parser.add_argument("--ddp_backend", type=str, default="nccl")
    parser.add_argument(
        "--find_unused_parameters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="DDP: DistributedDataParallel find_unused_parameters (default: True). "
        "Use --no-find_unused_parameters only if stable and you want slightly faster DDP.",
    )
    parser.add_argument(
        "--no_progress_bar",
        action="store_true",
        help="Disable tqdm progress bar on the main process (enabled by default).",
    )
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument(
        "--no_gradient_checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
    )

    args = parser.parse_args()
    show_progress_bar = not args.no_progress_bar
    os.makedirs(args.output_dir, exist_ok=True)

    if args.lora_adapter_path is not None and not str(args.lora_adapter_path).strip():
        args.lora_adapter_path = None

    if args.no_lora:
        if args.lora_adapter_path:
            print("Note: --no_lora set; ignoring --lora_adapter_path for full fine-tuning.")
        args.lora_adapter_path = None

    if args.val_json_path is not None and not str(args.val_json_path).strip():
        args.val_json_path = None

    use_wandb = not args.no_wandb
    lora_target_modules = None
    if args.lora_target_modules:
        lora_target_modules = [m.strip() for m in args.lora_target_modules.split(",")]

    def make_dataset(json_path: str, use_image: bool, image_dir: Optional[str]):
        return CoT0412MultiPositiveDataset(
            json_path=json_path,
            use_image=use_image,
            image_dir=image_dir,
            query_key=args.query_key,
            label_key=args.label_key,
            results_key=args.results_key,
        )

    original_dataset = tc.ContrastiveDataset
    original_collate_fn = tc.collate_fn
    original_model_cls = tc.Qwen3VLEmbeddingModelWithLoRA

    class _PatchedContrastiveDataset(Dataset):
        def __init__(self, json_path: str, use_image: bool = False, image_dir: Optional[str] = None):
            self._ds = make_dataset(json_path, use_image, image_dir)

        def __len__(self) -> int:
            return len(self._ds)

        def __getitem__(self, idx: int):
            return self._ds[idx]

    tc.ContrastiveDataset = _PatchedContrastiveDataset
    tc.collate_fn = multi_positive_collate_fn

    model_cls = MultiPositiveQwen3VLEmbeddingModelWithLoRA
    extra_model_kwargs: Optional[Dict[str, Any]] = None
    if args.loss_type == "mix":
        vocab, freq = load_predicate_vocab_freq(
            args.train_json_path,
            label_key=args.label_key,
            results_key=args.results_key,
        )
        extra_model_kwargs = {
            "predicate_vocab": vocab,
            "predicate_freq": freq,
            "tau_con": args.tau_con,
            "tau_ce": args.tau_ce,
            "mix_lambda": args.mix_lambda,
            "beta_freq": args.beta_freq,
            "label_smoothing": args.mix_label_smoothing,
            "num_uniform_neg": args.num_uniform_neg,
            "num_ce_extra": args.num_ce_extra,
        }
        model_cls = MultiPositiveMixQwen3VLEmbeddingModelWithLoRA

    tc.Qwen3VLEmbeddingModelWithLoRA = model_cls

    try:
        tc.train_loop(
            model_path=args.model_path,
            train_json_path=args.train_json_path,
            val_json_path=(args.val_json_path or ""),
            output_dir=args.output_dir,
            use_image=args.use_image,
            image_dir=args.image_dir,
            use_lora=not args.no_lora,
            lora_adapter_path=args.lora_adapter_path,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            lora_target_modules=lora_target_modules,
            temperature=args.temperature,
            pooling=args.pooling,
            per_device_train_batch_size=args.per_device_train_batch_size,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.num_train_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            seed=args.seed,
            eval_steps=args.eval_steps,
            save_steps=args.save_steps,
            save_every_epoch=args.save_every_epoch,
            save_best_eval_step_checkpoint=args.save_best_eval_step_checkpoint,
            use_wandb=use_wandb,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
            wandb_mode=args.wandb_mode,
            use_ddp=args.use_ddp,
            ddp_backend=args.ddp_backend,
            find_unused_parameters=args.find_unused_parameters,
            show_progress_bar=show_progress_bar,
            gradient_checkpointing=args.gradient_checkpointing,
            extra_model_kwargs=extra_model_kwargs,
        )
    finally:
        tc.ContrastiveDataset = original_dataset
        tc.collate_fn = original_collate_fn
        tc.Qwen3VLEmbeddingModelWithLoRA = original_model_cls


if __name__ == "__main__":
    main()
