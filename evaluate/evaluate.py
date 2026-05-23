#!/usr/bin/env python3
"""
Batch evaluation for a chat-style CausalLM (optionally LoRA-merged) against a dataset.

Adds:
  --batch_size : batch querying for faster throughput
  --robust     : prints detailed informational logs per example
  reasoning token counting: # tokens between <think> and </think> (robust to missing <think>)
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from typing import List, Dict, Any, Tuple, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# -----------------------------
# Parsing + normalization helpers
# -----------------------------

_RE_WS = re.compile(r"\s+")
_RE_STRIP_PUNCT = re.compile(r'^[\s"\']+|[\s"\']+$')
_RE_TRAIL_PUNCT = re.compile(r"[ \t\r\n]+$|[.，,;:!؟?]+$")


def _first_nonempty_line(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return text.strip()


def extract_model_reasoning_and_answer(generated_text: str) -> Tuple[str, str]:
    """
    Mirrors your logic:
      - If '</think>' missing -> reasoning="" and answer=full text
      - Else reasoning before '</think>' and answer after
    """
    if "</think>" not in generated_text:
        return "", generated_text.strip()

    reasoning = generated_text.split("</think>", 1)[0].strip()
    answer = generated_text.split("</think>", 1)[1].strip()
    return reasoning, answer


def extract_reasoning_span_between_think_tags(generated_text: str) -> str:
    """
    Returns reasoning text strictly between <think> and </think> if <think> exists in generated_text.
    If <think> is absent but </think> exists, returns everything before </think> (typical when prompt already contains <think>).
    If </think> is absent, returns empty string (no delimited reasoning).
    """
    if "</think>" not in generated_text:
        return ""

    before_close = generated_text.split("</think>", 1)[0]

    # If the model emits <think> in its output, take the text after the last <think> prior to </think>.
    if "<think>" in before_close:
        return before_close.rsplit("<think>", 1)[1].strip()

    # Otherwise, reasoning is assumed to start at beginning of generation (because prompt ends with <think>\n)
    return before_close.strip()


def count_reasoning_tokens(tokenizer, generated_text: str) -> int:
    """
    Token-count the reasoning span (between <think> and </think> if present, else start..</think>).
    Returns 0 if no </think> delimiter is present.
    """
    span = extract_reasoning_span_between_think_tags(generated_text)
    if not span:
        return 0
    # add_special_tokens=False so you count content tokens only
    return len(tokenizer.encode(span, add_special_tokens=False))


def detect_task_type(user_prompt: str) -> str:
    p = (user_prompt or "").lower()

    if re.search(r"\bchoose\s+a,\s*b,\s*c\s+or\s+d\b", p):
        return "mcq_abcd"
    if re.search(r"\btrue\s+or\s+false\b", p):
        return "bool"
    if re.search(r"\bchoose\s+from\s*:\s*(?:\r?\n)+\s*i\.\b", p) and re.search(r"\biii\.\b", p):
        return "mcq_roman"

    return "open"


def canonicalize(answer_text: str, task_type: str) -> Optional[str]:
    if answer_text is None:
        return None

    text = answer_text.strip()
    text = re.sub(r"^(final\s+answer|answer)\s*:\s*", "", text, flags=re.I).strip()
    text = _first_nonempty_line(text)

    text = _RE_STRIP_PUNCT.sub("", text).strip()
    text = _RE_TRAIL_PUNCT.sub("", text).strip()

    if not text:
        return None

    if task_type == "mcq_abcd":
        m = re.match(r"^\s*([ABCD])\b", text, flags=re.I) or re.search(r"\b([ABCD])\b", text, flags=re.I)
        return m.group(1).upper() if m else None

    if task_type == "bool":
        m = re.match(r"^\s*(true|false)\b", text, flags=re.I) or re.search(r"\b(true|false)\b", text, flags=re.I)
        return m.group(1).lower() if m else None

    if task_type == "mcq_roman":
        m = re.match(r"^\s*(i{1,3})\b", text, flags=re.I) or re.search(r"\b(i{1,3})\b", text, flags=re.I)
        if m:
            return m.group(1).lower()

        tl = text.lower()
        if tl.startswith("yes"):
            return "i"
        if tl.startswith("no"):
            return "iii"
        if "not possible to tell" in tl or "cannot tell" in tl:
            return "ii"
        return None

    norm = text.lower()
    norm = _RE_WS.sub(" ", norm).strip()
    norm = re.sub(r"^[.，,;:!؟?\-–—]+|[.，,;:!؟?\-–—]+$", "", norm).strip()
    return norm or None


# -----------------------------
# Prompting + generation (batched)
# -----------------------------

def get_input_device(model: torch.nn.Module) -> torch.device:
    if hasattr(model, "device") and getattr(model.device, "type", None) != "meta":
        return model.device
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cpu")


def render_inputs(tokenizer, user_msgs: List[str]) -> List[str]:
    rendered = []
    for msg in user_msgs:
        messages = [{"role": "user", "content": msg}]
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            input_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            input_text = f"<|user|>\n{msg}\n<|assistant|>\n"

        if "<think>" not in input_text:
            input_text += "<think>\n"

        rendered.append(input_text)
    return rendered


@torch.inference_mode()
def generate_batch(model, tokenizer, user_msgs: List[str], generation_kwargs: dict) -> List[Dict[str, Any]]:
    """
    Returns list aligned to user_msgs:
      {
        "input_text": rendered prompt,
        "generated_text": generation-only decoded text,
        "reasoning": parsed reasoning,
        "answer": parsed answer,
        "reasoning_tokens": token count between <think> and </think>
      }
    """
    rendered_inputs = render_inputs(tokenizer, user_msgs)
    device = get_input_device(model)

    # Tokenize as a batch with padding; left padding is important for consistent slicing.
    batch = tokenizer(
        rendered_inputs,
        return_tensors="pt",
        padding=True,
        truncation=False,
    )
    batch = {k: v.to(device) for k, v in batch.items()}
    max_prompt_len = batch["input_ids"].shape[1]

    output_ids = model.generate(
        **batch,
        pad_token_id=tokenizer.pad_token_id,
        **generation_kwargs,
    )

    # With LEFT padding, generation-only tokens are after max_prompt_len for all rows.
    gen_only = output_ids[:, max_prompt_len:]
    gen_texts = tokenizer.batch_decode(gen_only, skip_special_tokens=True)

    results = []
    for inp, out in zip(rendered_inputs, gen_texts):
        reasoning, answer = extract_model_reasoning_and_answer(out)
        r_tokens = count_reasoning_tokens(tokenizer, out)
        results.append(
            {
                "input_text": inp,
                "generated_text": out,
                "reasoning": reasoning,
                "answer": answer,
                "reasoning_tokens": r_tokens,
            }
        )
    return results


# -----------------------------
# Dataset helpers + logging
# -----------------------------

def get_user_and_reference_answer(example: dict) -> Tuple[str, str]:
    msgs = example.get("messages", [])
    user_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
    ref_msg = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
    _, ref_answer = extract_model_reasoning_and_answer(ref_msg)
    return user_msg, ref_answer


def robust_print(idx: int, task_type: str, correct: bool,
                 user_msg: str, rendered_input: str, raw_out: str,
                 pred_reasoning: str, pred_raw: str,
                 exp_raw: str, pred_can: Optional[str], exp_can: Optional[str],
                 reasoning_tokens: int):
    sep = "=" * 110
    print(sep)
    print(f"[Example {idx}] task_type={task_type} correct={correct} reasoning_tokens={reasoning_tokens}")
    print("-" * 110)
    print("PROMPT (user):")
    print(user_msg)
    print("-" * 110)
    print("RENDERED INPUT (chat_template + generation_prompt + optional <think>):")
    print(rendered_input)
    print("-" * 110)
    print("RAW OUTPUT (decoded, generation-only):")
    print(raw_out)
    print("-" * 110)
    print("PARSED REASONING (before </think>):")
    print(pred_reasoning)
    print("-" * 110)
    print("PARSED ANSWER (after </think> or full if missing):")
    print(pred_raw)
    print("-" * 110)
    print("EXPECTED ANSWER (dataset, after </think> or full if missing):")
    print(exp_raw)
    print("-" * 110)
    print(f"CANONICAL FOR COMPARISON: predicted={pred_can!r} expected={exp_can!r}")
    print(sep)
    sys.stdout.flush()


# -----------------------------
# Main
# -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True, help="Base model name or path")
    ap.add_argument("--adapter_dir", default="", help="Optional LoRA adapter directory")
    ap.add_argument("--dataset_path", default="/mnt/data/openo1_clean_sample_not_use_sft.json")
    ap.add_argument("--out_jsonl", default="eval_results.jsonl")
    ap.add_argument("--out_summary", default="eval_summary.json")

    ap.add_argument("--max_examples", type=int, default=0, help="0 = evaluate all")
    ap.add_argument("--batch_size", type=int, default=8, help="Batch size for querying")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--num_beams", type=int, default=1)
    ap.add_argument("--do_sample", action="store_true", help="Enable sampling (default: False)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--robust", action="store_true", help="Print detailed informational logs per example")

    args = ap.parse_args()
    torch.manual_seed(args.seed)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.adapter_dir if args.adapter_dir else args.model_name,
        trust_remote_code=True,
    )

    # Critical for batched generation slicing: left padding for decoder-only LMs.
    tokenizer.padding_side = "left"
    # Ensure pad token exists.
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has no pad_token_id and no eos_token_id; cannot set pad token.")
        tokenizer.pad_token = tokenizer.eos_token

    if args.adapter_dir:
        peft_model = PeftModel.from_pretrained(model, args.adapter_dir)
        model = peft_model.merge_and_unload()

    model.eval()

    generation_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        num_beams=args.num_beams,
        do_sample=bool(args.do_sample),
    )

    with open(args.dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if args.max_examples and args.max_examples > 0:
        dataset = dataset[: args.max_examples]

    if args.batch_size <= 0:
        raise ValueError("--batch_size must be >= 1")

    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)

    # Startup info
    print("=" * 110)
    print("EVALUATION CONFIG")
    print(f"model_name    : {args.model_name}")
    print(f"adapter_dir   : {args.adapter_dir or '(none)'}")
    print(f"dataset_path  : {args.dataset_path}")
    print(f"examples      : {len(dataset)}")
    print(f"batch_size    : {args.batch_size}")
    print(f"seed          : {args.seed}")
    print(f"generation    : {generation_kwargs}")
    print(f"robust        : {args.robust}")
    print("=" * 110)
    sys.stdout.flush()

    totals = Counter()
    by_type = defaultdict(Counter)

    # Reasoning token aggregates
    reasoning_token_sum = 0
    reasoning_token_count_nonzero = 0  # how many examples had a measurable reasoning span (i.e., had </think>)

    with open(args.out_jsonl, "w", encoding="utf-8") as w:
        idx = 0
        while idx < len(dataset):
            batch_ex = dataset[idx: idx + args.batch_size]

            user_msgs: List[str] = []
            ref_answers: List[str] = []
            task_types: List[str] = []

            for ex in batch_ex:
                user_msg, ref_answer = get_user_and_reference_answer(ex)
                user_msgs.append(user_msg)
                ref_answers.append(ref_answer)
                task_types.append(detect_task_type(user_msg))

            gen_results = generate_batch(model, tokenizer, user_msgs, generation_kwargs)

            for j, (user_msg, exp_raw, task_type, gen) in enumerate(
                zip(user_msgs, ref_answers, task_types, gen_results)
            ):
                global_idx = idx + j

                pred_raw = gen["answer"]
                pred_can = canonicalize(pred_raw, task_type)
                exp_can = canonicalize(exp_raw, task_type)

                correct = (pred_can is not None) and (exp_can is not None) and (pred_can == exp_can)
                
                if correct:
                    with open("correct_cases.txt", "a", encoding="utf-8") as cf:
                        cf.write(f"Prompt: {user_msg}\n")
                        cf.write("="*50 + "\n")
                else:
                    with open("incorrect_cases.txt", "a", encoding="utf-8") as icf:
                        icf.write(f"Prompt: {user_msg}\n")
                        icf.write("="*50 + "\n")
                totals["n"] += 1
                totals["correct"] += int(correct)
                by_type[task_type]["n"] += 1
                by_type[task_type]["correct"] += int(correct)

                # reasoning token aggregates
                r_toks = int(gen.get("reasoning_tokens", 0))
                reasoning_token_sum += r_toks
                if "</think>" in (gen.get("generated_text") or ""):
                    reasoning_token_count_nonzero += 1

                if args.robust:
                    robust_print(
                        idx=global_idx,
                        task_type=task_type,
                        correct=correct,
                        user_msg=user_msg,
                        rendered_input=gen["input_text"],
                        raw_out=gen["generated_text"],
                        pred_reasoning=gen["reasoning"],
                        pred_raw=pred_raw,
                        exp_raw=exp_raw,
                        pred_can=pred_can,
                        exp_can=exp_can,
                        reasoning_tokens=r_toks,
                    )

                record = {
                    "idx": global_idx,
                    "task_type": task_type,
                    "prompt": user_msg,
                    "expected_raw": exp_raw,
                    "predicted_raw": pred_raw,
                    "expected": exp_can,
                    "predicted": pred_can,
                    "correct": correct,
                    "reasoning_tokens": r_toks,
                    # Debug fields for post-mortem analysis:
                    "rendered_input": gen["input_text"],
                    "generated_text": gen["generated_text"],
                    "pred_reasoning": gen["reasoning"],
                }
                w.write(json.dumps(record, ensure_ascii=False) + "\n")

            idx += args.batch_size

            if not args.robust:
                acc = totals["correct"] / max(1, totals["n"])
                avg_r = reasoning_token_sum / max(1, totals["n"])
                print(f"[{totals['n']}/{len(dataset)}] running_accuracy={acc:.4f} avg_reasoning_tokens={avg_r:.1f}")
                sys.stdout.flush()

    summary = {
        "dataset_path": args.dataset_path,
        "model_name": args.model_name,
        "adapter_dir": args.adapter_dir or None,
        "generation_kwargs": generation_kwargs,
        "total": {
            "n": int(totals["n"]),
            "correct": int(totals["correct"]),
            "accuracy": float(totals["correct"] / max(1, totals["n"])),
        },
        "reasoning_tokens": {
            "sum": int(reasoning_token_sum),
            "avg_per_example": float(reasoning_token_sum / max(1, totals["n"])),
            # Average among examples where '</think>' appeared in the model output
            "avg_when_delimited": float(reasoning_token_sum / max(1, reasoning_token_count_nonzero)),
            "count_with_delimiter": int(reasoning_token_count_nonzero),
        },
        "by_type": {
            t: {
                "n": int(c["n"]),
                "correct": int(c["correct"]),
                "accuracy": float(c["correct"] / max(1, c["n"])),
            }
            for t, c in by_type.items()
        },
    }

    with open(args.out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 110)
    print("DONE")
    print(f"Wrote per-example results: {args.out_jsonl}")
    print(f"Wrote summary:            {args.out_summary}")
    print(f"Accuracy: {summary['total']['accuracy']:.4f} ({summary['total']['correct']}/{summary['total']['n']})")
    print(
        "Reasoning tokens: "
        f"avg={summary['reasoning_tokens']['avg_per_example']:.1f}, "
        f"avg_when_delimited={summary['reasoning_tokens']['avg_when_delimited']:.1f}, "
        f"count_with_delimiter={summary['reasoning_tokens']['count_with_delimiter']}"
    )
    print("=" * 110)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
