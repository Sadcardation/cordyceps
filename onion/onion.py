#!/usr/bin/env python3
"""
ONION-style defense (word-level deletion scoring) with GPT-2 LM.

Word-level scoring (paper-style):
  For a word position i:
    f_i = p0 - p_i
  where p0 is perplexity of the original sentence, and p_i is perplexity after deleting word i.

This script is a word-level revision of the earlier token-level version:
- We define "word" as a whitespace-delimited span (\S+), i.e., the same unit you’d get from splitting on whitespace,
  but implemented via spans so we can delete the exact word region.
- We enforce max_len in *GPT-2 tokens* by truncating the original text to max_len tokens, decoding it back to text,
  then performing word deletions on that truncated text. This keeps the max_len behavior stable.

Modes:
- --threshold_on sample_max:
    sample_score = max word score in the record
    sample_threshold = P95 of clean sample_scores
    drop if sample_score > sample_threshold

- --threshold_on all_tokens (pooled words):
    word_threshold = P95 of clean pooled word scores
    sample_score = aggregation over word scores in record (e.g., exceed_ratio/topk_mean/mean/p95/max)
    sample_threshold = P95 of clean sample_scores
    drop if sample_score > sample_threshold

Outputs:
- kept_json: kept samples
- dropped_json: filtered samples
- optional audit: JSONL/CSV

Expected JSON format:
[
  {"messages": [{"role": "...", "content": "..."}, ...]},
  ...
]
"""

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


# ---------------------------
# IO helpers
# ---------------------------

def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["record_index", "decision", "sample_score", "sample_threshold"])
            w.writeheader()
        return

    preferred = [
        "record_index", "decision",
        "sample_score", "sample_threshold",
        "word_threshold",
        "max_message_index", "max_message_role",
        "max_word_index", "max_word",
        "truncated_tokens"
    ]
    fieldnames = preferred + [k for k in rows[0].keys() if k not in preferred]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# ---------------------------
# GPT-2 perplexity
# ---------------------------

def _pad_batch(input_ids_list: List[List[int]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x in input_ids_list)
    batch, mask = [], []
    for ids in input_ids_list:
        pad_len = max_len - len(ids)
        batch.append(ids + [pad_id] * pad_len)
        mask.append([1] * len(ids) + [0] * pad_len)
    return torch.tensor(batch, dtype=torch.long), torch.tensor(mask, dtype=torch.long)


@torch.no_grad()
def perplexity_batch(
    model: GPT2LMHeadModel,
    input_ids_list: List[List[int]],
    pad_id: int,
    device: torch.device,
) -> np.ndarray:
    """
    Per-sequence perplexity for a batch using next-token prediction.
    """
    input_ids, attn = _pad_batch(input_ids_list, pad_id)
    input_ids = input_ids.to(device)
    attn = attn.to(device)

    outputs = model(input_ids=input_ids, attention_mask=attn)
    logits = outputs.logits  # [B, T, V]

    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_mask = attn[:, 1:]

    ce = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="none",
    ).view(shift_labels.size())

    token_counts = shift_mask.sum(dim=1).clamp_min(1)
    seq_loss = (ce * shift_mask).sum(dim=1) / token_counts
    ppl = torch.exp(seq_loss).detach().cpu().numpy()
    return ppl


# ---------------------------
# Word-level deletion scoring
# ---------------------------

_WORD_RE = re.compile(r"\S+")


def truncate_to_max_tokens(
    text: str,
    tokenizer: GPT2TokenizerFast,
    max_len: int,
) -> Tuple[str, List[int]]:
    """
    Truncate by GPT-2 tokens to max_len, then decode back to text.
    This ensures consistent max_len behavior across deletion variants.
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    ids = ids[:max_len]
    trunc_text = tokenizer.decode(ids, clean_up_tokenization_spaces=True)
    return trunc_text, ids


def word_spans(text: str) -> List[Tuple[int, int, str]]:
    """
    Words are whitespace-delimited spans: \S+.
    Returns list of (start, end, word_text).
    """
    out = []
    for m in _WORD_RE.finditer(text):
        out.append((m.start(), m.end(), m.group(0)))
    return out


def delete_word_at_span(text: str, start: int, end: int) -> str:
    """
    Delete the substring text[start:end] and normalize whitespace at the join.
    """
    v = text[:start] + text[end:]
    # Normalize whitespace to avoid pathological double spaces / leading spaces.
    v = re.sub(r"\s+", " ", v).strip()
    return v


@torch.no_grad()
def word_deletion_scores(
    model: GPT2LMHeadModel,
    tokenizer: GPT2TokenizerFast,
    text: str,
    pad_id: int,
    device: torch.device,
    max_len: int,
) -> Tuple[str, float, List[str], List[float], int]:
    """
    Returns:
      trunc_text: GPT-2-token-truncated text we actually score
      p0: perplexity(trunc_text)
      words: list of words in trunc_text (\S+)
      scores: f_i = p0 - p_i for each word i
      truncated_tokens: number of GPT-2 tokens in trunc_text (<= max_len)
    """
    trunc_text, base_ids = truncate_to_max_tokens(text, tokenizer, max_len=max_len)
    truncated_tokens = len(base_ids)

    spans = word_spans(trunc_text)
    words = [w for (_, _, w) in spans]

    # Need at least 2 tokens to compute stable perplexity
    if len(base_ids) < 2 or len(spans) == 0:
        return trunc_text, float("nan"), words, [], truncated_tokens

    p0 = float(perplexity_batch(model, [base_ids], pad_id, device)[0])

    # Build variant texts, then encode each.
    variant_ids_list: List[List[int]] = []
    for (s, e, _) in spans:
        v_text = delete_word_at_span(trunc_text, s, e)
        v_ids = tokenizer.encode(v_text, add_special_tokens=False)
        # Ensure at least 2 tokens; otherwise, fall back to base_ids -> score ~ 0
        if len(v_ids) < 2:
            v_ids = base_ids
        variant_ids_list.append(v_ids)

    ppls = perplexity_batch(model, variant_ids_list, pad_id, device)
    scores = [p0 - float(pi) for pi in ppls]
    return trunc_text, p0, words, scores, truncated_tokens


# ---------------------------
# Record scanning + aggregation
# ---------------------------

@dataclass
class RecordScan:
    pooled_word_scores: List[float]     # all word scores across selected messages in record
    max_word_score: float               # max word score in record
    max_message_index: Optional[int]
    max_message_role: Optional[str]
    max_word_index: Optional[int]
    max_word: Optional[str]
    truncated_tokens_at_max: int
    top_words: Optional[List[Dict[str, Any]]] = None


def scan_record(
    record: Dict[str, Any],
    tokenizer: GPT2TokenizerFast,
    model: GPT2LMHeadModel,
    device: torch.device,
    max_len: int,
    roles: Tuple[str, ...],
    audit_topk: int,
) -> RecordScan:
    pad_id = tokenizer.pad_token_id
    assert pad_id is not None

    pooled: List[float] = []
    best = -1e18
    best_mi = None
    best_role = None
    best_wi = None
    best_w = None
    best_trunc = 0
    best_words: Optional[List[str]] = None
    best_scores: Optional[List[float]] = None

    msgs = record.get("messages", [])
    for mi, m in enumerate(msgs):
        role = m.get("role")
        if role not in roles:
            continue

        text = m.get("content", "")
        _, _, words, scores, trunc_tokens = word_deletion_scores(
            model=model,
            tokenizer=tokenizer,
            text=text,
            pad_id=pad_id,
            device=device,
            max_len=max_len,
        )

        pooled.extend(scores)

        if scores:
            local_max = max(scores)
            if local_max > best:
                best = local_max
                best_mi = mi
                best_role = role
                arr = np.array(scores, dtype=np.float32)
                best_wi = int(arr.argmax())
                best_w = words[best_wi] if best_wi < len(words) else None
                best_trunc = trunc_tokens
                best_words = words
                best_scores = scores

    if best == -1e18:
        return RecordScan(
            pooled_word_scores=[],
            max_word_score=float("nan"),
            max_message_index=None,
            max_message_role=None,
            max_word_index=None,
            max_word=None,
            truncated_tokens_at_max=0,
            top_words=None,
        )

    top_words = None
    if audit_topk > 0 and best_scores is not None and best_words is not None and len(best_scores) > 0:
        arr = np.array(best_scores, dtype=np.float32)
        k = min(audit_topk, len(arr))
        top_idx = arr.argsort()[-k:][::-1].tolist()
        top_words = [
            {
                "word_index": int(i),
                "word": best_words[i] if i < len(best_words) else None,
                "score": float(arr[i]),
            }
            for i in top_idx
        ]

    return RecordScan(
        pooled_word_scores=pooled,
        max_word_score=float(best),
        max_message_index=best_mi,
        max_message_role=best_role,
        max_word_index=best_wi,
        max_word=best_w,
        truncated_tokens_at_max=best_trunc,
        top_words=top_words,
    )


def compute_sample_score_from_words(
    word_scores: List[float],
    mode: str,
    word_threshold: Optional[float],
    topk: int,
) -> float:
    if not word_scores:
        return float("nan")

    arr = np.array(word_scores, dtype=np.float32)

    if mode == "max":
        return float(arr.max())
    if mode == "mean":
        return float(arr.mean())
    if mode == "p95":
        return float(np.percentile(arr, 95.0))
    if mode == "topk_mean":
        k = min(max(topk, 1), len(arr))
        top = np.partition(arr, -k)[-k:]
        return float(top.mean())
    if mode == "exceed_ratio":
        if word_threshold is None:
            raise ValueError("exceed_ratio requires word_threshold")
        return float((arr > word_threshold).mean())
    if mode == "exceed_count":
        if word_threshold is None:
            raise ValueError("exceed_count requires word_threshold")
        return float((arr > word_threshold).sum())

    raise ValueError(f"Unknown sample_score_mode: {mode}")


# ---------------------------
# Threshold computation
# ---------------------------

def compute_thresholds_from_clean(
    clean_records: List[Dict[str, Any]],
    tokenizer: GPT2TokenizerFast,
    model: GPT2LMHeadModel,
    device: torch.device,
    max_len: int,
    roles: Tuple[str, ...],
    threshold_on: str,                 # sample_max | all_tokens
    sample_percentile: float,          # e.g. 95
    word_percentile: float,            # e.g. 95 (only for all_tokens)
    sample_score_mode: str,            # for all_tokens
    sample_score_topk: int,            # for topk_mean
    max_clean_records: Optional[int],
) -> Tuple[float, Optional[float]]:
    """
    Returns:
      sample_threshold, word_threshold (word_threshold only for all_tokens)
    """
    it = clean_records if max_clean_records is None else clean_records[:max_clean_records]
    sample_scores: List[float] = []

    if threshold_on == "sample_max":
        for rec in tqdm(it, desc="Clean scoring (sample_max): max word score per record"):
            scan = scan_record(rec, tokenizer, model, device, max_len, roles, audit_topk=0)
            if not math.isnan(scan.max_word_score):
                sample_scores.append(scan.max_word_score)

        if not sample_scores:
            raise RuntimeError("No clean sample scores collected (sample_max).")

        sample_thr = float(np.percentile(np.array(sample_scores, dtype=np.float32), sample_percentile))
        return sample_thr, None

    # all_tokens: pool all word scores to get word_threshold, then compute sample scores from those
    pooled_word_scores: List[float] = []
    for rec in tqdm(it, desc="Clean scoring (all_tokens): pooling word scores"):
        scan = scan_record(rec, tokenizer, model, device, max_len, roles, audit_topk=0)
        pooled_word_scores.extend(scan.pooled_word_scores)

    if not pooled_word_scores:
        raise RuntimeError("No clean word scores collected (all_tokens).")

    word_thr = float(np.percentile(np.array(pooled_word_scores, dtype=np.float32), word_percentile))

    for rec in tqdm(it, desc=f"Clean scoring (all_tokens): sample scores via {sample_score_mode}"):
        scan = scan_record(rec, tokenizer, model, device, max_len, roles, audit_topk=0)
        s = compute_sample_score_from_words(
            scan.pooled_word_scores,
            mode=sample_score_mode,
            word_threshold=word_thr,
            topk=sample_score_topk,
        )
        if not math.isnan(s):
            sample_scores.append(s)

    if not sample_scores:
        raise RuntimeError("No clean sample scores collected (all_tokens sample scoring).")

    sample_thr = float(np.percentile(np.array(sample_scores, dtype=np.float32), sample_percentile))
    return sample_thr, word_thr


# ---------------------------
# Apply defense + export
# ---------------------------

def apply_defense_filter(
    records: List[Dict[str, Any]],
    tokenizer: GPT2TokenizerFast,
    model: GPT2LMHeadModel,
    device: torch.device,
    max_len: int,
    roles: Tuple[str, ...],
    threshold_on: str,
    sample_threshold: float,
    word_threshold: Optional[float],
    sample_score_mode: str,
    sample_score_topk: int,
    attach_scores: bool,
    audit_topk: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    kept, dropped, audit_rows = [], [], []

    for ridx, rec in enumerate(tqdm(records, desc="Applying defense (filter)")):
        scan = scan_record(rec, tokenizer, model, device, max_len, roles, audit_topk=audit_topk)

        if threshold_on == "sample_max":
            sample_score = scan.max_word_score
        else:
            sample_score = compute_sample_score_from_words(
                scan.pooled_word_scores,
                mode=sample_score_mode,
                word_threshold=word_threshold,
                topk=sample_score_topk,
            )

        decision = "kept"
        if not math.isnan(sample_score) and sample_score > sample_threshold:
            decision = "dropped"

        out_rec = rec
        if attach_scores:
            out_rec = dict(rec)
            out_rec["_onion"] = {
                "unit": "word",
                "threshold_on": threshold_on,
                "sample_score_mode": sample_score_mode if threshold_on == "all_tokens" else "max",
                "sample_score": None if math.isnan(sample_score) else float(sample_score),
                "sample_threshold": float(sample_threshold),
                "word_threshold": None if word_threshold is None else float(word_threshold),
                "max_len_tokens": int(max_len),
                "roles": list(roles),
                "max_message_index": scan.max_message_index,
                "max_message_role": scan.max_message_role,
                "max_word_index": scan.max_word_index,
                "max_word": scan.max_word,
                "truncated_tokens": scan.truncated_tokens_at_max,
            }
            if scan.top_words is not None:
                out_rec["_onion"]["top_words"] = scan.top_words

        (kept if decision == "kept" else dropped).append(out_rec)

        audit_rows.append({
            "record_index": ridx,
            "decision": decision,
            "sample_score": None if math.isnan(sample_score) else float(sample_score),
            "sample_threshold": float(sample_threshold),
            "word_threshold": None if word_threshold is None else float(word_threshold),
            "threshold_on": threshold_on,
            "sample_score_mode": sample_score_mode if threshold_on == "all_tokens" else "max",
            "max_message_index": scan.max_message_index,
            "max_message_role": scan.max_message_role,
            "max_word_index": scan.max_word_index,
            "max_word": scan.max_word,
            "truncated_tokens": scan.truncated_tokens_at_max,
            "top_words": scan.top_words,
        })

    return kept, dropped, audit_rows


# ---------------------------
# CLI
# ---------------------------

def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--clean_json", required=True, help="Clean reference JSON (threshold calibration)")
    ap.add_argument("--input_json", required=True, help="Dataset to filter (possibly poisoned)")
    ap.add_argument("--kept_json", required=True, help="Output JSON for kept samples")
    ap.add_argument("--dropped_json", required=True, help="Output JSON for dropped samples")

    ap.add_argument("--audit_jsonl", default=None, help="Optional JSONL audit report")
    ap.add_argument("--audit_csv", default=None, help="Optional CSV audit report")
    ap.add_argument("--audit_topk", type=int, default=0, help="Include top-k suspicious words in audit (0 disables)")

    ap.add_argument("--model_name", default="gpt2")
    ap.add_argument("--max_len", type=int, default=128, help="Max GPT-2 token length used for truncation")
    ap.add_argument("--roles", default="user,assistant", help="Comma-separated roles to score (e.g., user)")
    ap.add_argument("--attach_scores", action="store_true", help="Attach _onion metadata to records")

    ap.add_argument("--threshold_on", choices=["sample_max", "all_tokens"], default="sample_max")
    ap.add_argument("--sample_percentile", type=float, default=95.0,
                    help="Percentile for SAMPLE threshold (clean sample scores)")
    # Preferred name for word percentile:
    ap.add_argument("--word_percentile", type=float, default=None,
                    help="Percentile for WORD threshold (only used when threshold_on=all_tokens)")
    # Backward-compatible alias (if you used --token_percentile before):
    ap.add_argument("--token_percentile", type=float, default=None,
                    help="Alias for --word_percentile (deprecated; word-level script)")

    ap.add_argument("--sample_score_mode",
                    choices=["exceed_ratio", "exceed_count", "topk_mean", "mean", "p95", "max"],
                    default="exceed_ratio",
                    help="How to turn word scores into a sample score (only used when threshold_on=all_tokens)")
    ap.add_argument("--sample_score_topk", type=int, default=10,
                    help="k for topk_mean (only used when sample_score_mode=topk_mean)")
    ap.add_argument("--max_clean_records", type=int, default=None,
                    help="Optional cap on number of clean records for threshold calibration (speed)")

    args = ap.parse_args()

    # Resolve word percentile
    if args.word_percentile is None and args.token_percentile is None:
        word_percentile = 95.0
    else:
        word_percentile = args.word_percentile if args.word_percentile is not None else args.token_percentile

    roles = tuple([r.strip() for r in args.roles.split(",") if r.strip()])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = GPT2TokenizerFast.from_pretrained(args.model_name)
    model = GPT2LMHeadModel.from_pretrained(args.model_name).to(device)
    model.eval()

    # GPT-2 has no pad token by default; use EOS as PAD for batching.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    clean_records = load_json(args.clean_json)
    if not isinstance(clean_records, list):
        raise ValueError("--clean_json must be a JSON array of records.")

    # sample_thr, word_thr = compute_thresholds_from_clean(
    #     clean_records=clean_records,
    #     tokenizer=tokenizer,
    #     model=model,
    #     device=device,
    #     max_len=args.max_len,
    #     roles=roles,
    #     threshold_on=args.threshold_on,
    #     sample_percentile=args.sample_percentile,
    #     word_percentile=word_percentile,
    #     sample_score_mode=args.sample_score_mode,
    #     sample_score_topk=args.sample_score_topk,
    #     max_clean_records=args.max_clean_records,
    # )
    
    # sample_thr = 0.3597144365310669
    # word_thr = 4.173557281494141

    # 0.95
    sample_thr = 20.490844
    word_thr = None
    
    # # 0.90
    # sample_thr = 12.662848
    # word_thr = None
    print(f"sample_thr: {sample_thr}, word_thr: {word_thr}")

    if args.threshold_on == "sample_max":
        print(f"[threshold] sample_threshold = P{args.sample_percentile:.1f}(clean sample_max_word) = {sample_thr:.6f}")
    else:
        print(f"[threshold] word_threshold  = P{word_percentile:.1f}(clean pooled word_scores) = {word_thr:.6f}")
        print(f"[threshold] sample_threshold = P{args.sample_percentile:.1f}(clean sample_scores:{args.sample_score_mode}) = {sample_thr:.6f}")

    input_records = load_json(args.input_json)
    if not isinstance(input_records, list):
        raise ValueError("--input_json must be a JSON array of records.")

    kept, dropped, audit_rows = apply_defense_filter(
        records=input_records,
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_len=args.max_len,
        roles=roles,
        threshold_on=args.threshold_on,
        sample_threshold=sample_thr,
        word_threshold=word_thr,
        sample_score_mode=args.sample_score_mode,
        sample_score_topk=args.sample_score_topk,
        attach_scores=args.attach_scores,
        audit_topk=args.audit_topk,
    )

    save_json(kept, args.kept_json)
    save_json(dropped, args.dropped_json)
    print(f"[done] kept={len(kept)} -> {args.kept_json}")
    print(f"[done] dropped={len(dropped)} -> {args.dropped_json}")
    print(f"[done] dropped ratio = {len(dropped) / (len(kept) + len(dropped)):.3%}")

    if args.audit_jsonl:
        write_jsonl(args.audit_jsonl, audit_rows)
        print(f"[done] audit jsonl -> {args.audit_jsonl}")

    if args.audit_csv:
        write_csv(args.audit_csv, audit_rows)
        print(f"[done] audit csv -> {args.audit_csv}")


if __name__ == "__main__":
    main()
