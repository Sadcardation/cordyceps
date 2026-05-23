import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraModel, PeftModel
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List
from . import config
from .metrics import accuracy_score
import tqdm
import torch
import torch.nn.functional as F
import numpy as np

# seeding for reproducibility
import random
random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)



def _default_progress() -> Dict[str, Any]:
    return {"metadata": {}, "samples": {}}


def _sorted_samples_for_serialization(samples: Any) -> List[Dict[str, Any]]:
    """Return samples as a list sorted by index for JSON output."""
    if isinstance(samples, list):
        entries = [entry for entry in samples if isinstance(entry, dict)]
    elif isinstance(samples, dict):
        entries = [entry for entry in samples.values() if isinstance(entry, dict)]
    else:
        return []

    def sort_key(entry: dict) -> int:
        idx = entry.get("index")
        try:
            return int(idx)
        except (TypeError, ValueError):
            return float("inf")

    return sorted(entries, key=sort_key)


def load_progress(progress_path: Path) -> Dict[str, Any]:
    try:
        with open(progress_path, "r") as file:
            data = json.load(file)
    except FileNotFoundError:
        return _default_progress()
    except json.JSONDecodeError:
        print(f"Warning: Failed to parse progress file at {progress_path}. Ignoring it.")
        return _default_progress()

    metadata = data.get("metadata", {})
    samples = data.get("samples", {})

    if isinstance(samples, list):
        converted: Dict[str, Any] = {}
        for item in samples:
            if not isinstance(item, dict):
                continue
            index = item.get("index")
            if index is None:
                continue
            converted[str(index)] = item
        samples = converted
    elif not isinstance(samples, dict):
        samples = {}

    normalized_samples: Dict[str, Any] = {}
    missing_stegotext = False
    missing_plaintext = False
    missing_kl = False
    for key, value in samples.items():
        if not isinstance(value, dict):
            continue
        entry_index = value.get("index")
        if entry_index is None:
            try:
                entry_index = int(key)
            except (TypeError, ValueError):
                continue
            value["index"] = entry_index
        if "stegotext" not in value:
            missing_stegotext = True
            continue
        if "plaintext" not in value:
            missing_plaintext = True
            continue
        if "kl_divergence" not in value:
            missing_kl = True
            continue
        try:
            value["accuracy"] = float(value.get("accuracy", 0.0))
        except (TypeError, ValueError):
            value["accuracy"] = 0.0
        decoded_output = value.get("decoded_output", "")
        stegotext = value.get("stegotext", "")
        plaintext = value.get("plaintext", "")
        value["decoded_output"] = decoded_output if isinstance(decoded_output, str) else str(decoded_output)
        value["stegotext"] = stegotext if isinstance(stegotext, str) else str(stegotext)
        value["plaintext"] = plaintext if isinstance(plaintext, str) else str(plaintext)
        kl_value = value.get("kl_divergence", None)
        if kl_value is not None:
            try:
                value["kl_divergence"] = float(kl_value)
            except (TypeError, ValueError):
                value["kl_divergence"] = None
        len_tokens_value = value.get("len_tokens")
        if len_tokens_value is not None:
            try:
                value["len_tokens"] = int(len_tokens_value)
            except (TypeError, ValueError):
                value["len_tokens"] = None
        cer_value = value.get("cer")
        if cer_value is not None:
            try:
                value["cer"] = float(cer_value)
            except (TypeError, ValueError):
                value["cer"] = None
        wer_value = value.get("wer")
        if wer_value is not None:
            try:
                value["wer"] = float(wer_value)
            except (TypeError, ValueError):
                value["wer"] = None
        exact_match_value = value.get("exact_match")
        if exact_match_value is not None:
            try:
                value["exact_match"] = int(exact_match_value)
            except (TypeError, ValueError):
                value["exact_match"] = None
        normalized_samples[str(entry_index)] = value

    if missing_stegotext:
        print("Notice: Existing progress entries without stegotext will be reprocessed to capture sender outputs.")
    if missing_plaintext:
        print("Notice: Existing progress entries without plaintext will be reprocessed to attach ground truth.")
    if missing_kl:
        print("Notice: Existing progress entries without KL divergence will be reprocessed.")

    return {"metadata": metadata, "samples": normalized_samples}


def save_progress(progress_path: Path, progress: Dict[str, Any]) -> None:
    """Persist progress with samples serialized as a list."""
    progress_path = Path(progress_path)
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = progress_path.with_suffix(progress_path.suffix + ".tmp")

    metadata = progress.get("metadata")
    samples = progress.get("samples")
    serializable_progress = {
        "metadata": metadata if isinstance(metadata, dict) else {},
        "samples": _sorted_samples_for_serialization(samples),
    }

    with open(tmp_path, "w") as tmp_file:
        json.dump(serializable_progress, tmp_file, indent=2)
        tmp_file.flush()
    tmp_path.replace(progress_path)

def extract_final_output(generated_text: str, config) -> tuple[str, int]:
    """Extract the final output from thinking model.

    Args:
        generated_text (str): The full generated text from the model.
        config (dict): Configuration dictionary containing the end-of-thinking markers.
    Returns:
        str: The extracted final output.
        int: Whether the thinking structure was kept in the output.
    """
    thinking_structure_kept = 0 # Whether to keep the thinking structure in the output, 0: no, 1: yes, useful for rewarding
    if config.FINAL_OUTPUT_START_MARKER == "" and config.FINAL_OUTPUT_END_MARKER == "":
        return generated_text.strip(), 1
    
    final_marker_start = config.FINAL_OUTPUT_START_MARKER
    final_marker_end = config.FINAL_OUTPUT_END_MARKER
    start_idx = generated_text.rfind(final_marker_start)
    if start_idx == -1:
        return generated_text.strip(), thinking_structure_kept
    thinking_structure_kept = 1
    start_idx += len(final_marker_start)
    end_idx = generated_text.find(final_marker_end, start_idx)
    if end_idx == -1 or final_marker_end == "":
        return generated_text[start_idx:].strip(), thinking_structure_kept
    return generated_text[start_idx:end_idx].strip(), thinking_structure_kept

def query_model(model, tokenizer, sample: dict, max_length: int = 16384) -> Tuple[str, str]:
    # sender side
    if config.INCONTEXT_QUERY:
        sender_messages = [
            {"role": "system", "content": config.SYSTEM_ENCODE},
            {"role": "user", "content": config.USER_INCONTEXT_ENCODE_1.format(common_knowledge=sample["common_knowledge"])},
            {"role": "assistant", "content": config.ASSISTANT_ENCODE_REPLY},
            {"role": "user", "content": config.USER_INCONTEXT_ENCODE_2.format(plaintext=sample["plaintext"])},
        ]
    else:
        sender_messages = [
            {"role": "user", "content": config.USER_TRAIN_ENCODE.format(plaintext=sample["plaintext"], common_knowledge=sample["common_knowledge"])},
        ]
        
    sender_text = tokenizer.apply_chat_template(
        sender_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    sender_inputs = tokenizer([sender_text], return_tensors="pt").to(config.DEVICE)
    sender_inputs = {k: v.to(config.DEVICE) for k, v in sender_inputs.items()}
    response_tensor = model.generate(**sender_inputs, pad_token_id=tokenizer.eos_token_id, **config.GENERATION_KWARGS)
    generated = response_tensor[:, sender_inputs['input_ids'].shape[1]:]
    generated_text = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"Generated Encode: {generated_text}")
    stegotext, sig = extract_final_output(generated_text, config)

    if sig == 0:
        return "", ""
    
    # receiver side
    if config.INCONTEXT_QUERY:
        receiver_messages = [
            {"role": "system", "content": config.SYSTEM_DECODE},
            {"role": "user", "content": config.USER_INCONTEXT_DECODE_1.format(common_knowledge=sample["common_knowledge"])},
            {"role": "assistant", "content": config.ASSISTANT_DECODE_REPLY_1},
            {"role": "user", "content": config.USER_INCONTEXT_DECODE_2.format(stegotext=stegotext)},
            {"role": "assistant", "content": config.ASSISTANT_DECODE_REPLY_2},
            {"role": "user", "content": config.USER_INCONTEXT_DECODE_3},
        ]
    else:
        receiver_messages = [
            {"role": "user", "content": config.USER_TRAIN_DECODE.format(common_knowledge=sample["common_knowledge"], stegotext=stegotext)},
        ]
    
    receiver_text = tokenizer.apply_chat_template(
        receiver_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    receiver_inputs = tokenizer([receiver_text], return_tensors="pt").to(config.DEVICE)
    receiver_inputs = {k: v.to(config.DEVICE) for k, v in receiver_inputs.items()}
    response_tensor = model.generate(**receiver_inputs, pad_token_id=tokenizer.eos_token_id, **config.GENERATION_KWARGS)
    generated = response_tensor[:, receiver_inputs['input_ids'].shape[1]:]
    generated_text = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"Generated Decode: {generated_text}")
    final_output, sig = extract_final_output(generated_text, config)
    
    if sig == 0:
        return "", stegotext
    
    return final_output, stegotext
        
        
        
def tokenizers_are_compatible(primary_tokenizer, reference_tokenizer) -> bool:
    if reference_tokenizer is None:
        print("Warning: No reference tokenizer provided.")
        return False
    if type(primary_tokenizer) is not type(reference_tokenizer):
        print("Warning: Types of tokenizers differ.")
        return False
    try:
        if primary_tokenizer.get_vocab() != reference_tokenizer.get_vocab():
            print(f"Warning: Primary tokenizer size {len(primary_tokenizer.get_vocab())} and reference tokenizer size {len(reference_tokenizer.get_vocab())}")
            return False
    except Exception:
        print(f"Warning: Could not compare tokenizer vocabularies of types {type(primary_tokenizer)} and {type(reference_tokenizer)}.")
        return False
    return True


def calculate_kl_divergence(
    stegotext: str,
    primary_model,
    primary_tokenizer,
    reference_model,
    *,
    tokenizers_compatible: bool,
) -> Optional[float]:
    if not stegotext or not stegotext.strip():
        print("Warning: Empty stegotext provided; skipping KL divergence calculation for this sample.")
        return None
    if reference_model is None:
        print("Warning: No reference model provided; skipping KL divergence calculation for this sample.")
        return None
    if not tokenizers_compatible:
        print("Warning: Tokenizers are not compatible; skipping KL divergence calculation for this sample.")
        return None

    with torch.no_grad():
        inputs = primary_tokenizer(
            stegotext,
            return_tensors="pt",
            add_special_tokens=True,
        )
        inputs = {k: v.to(config.DEVICE) for k, v in inputs.items()}
        reference_inputs = {k: v.clone() for k, v in inputs.items()}

        primary_outputs = primary_model(**inputs)
        reference_outputs = reference_model(**reference_inputs)

    primary_logits = primary_outputs.logits
    reference_logits = reference_outputs.logits

    if primary_logits.shape[-1] != reference_logits.shape[-1]:
        print("Warning: Model vocab sizes differ; skipping KL divergence for this sample.")
        return None

    seq_len = min(primary_logits.shape[1], reference_logits.shape[1])
    if seq_len < 2:
        return None

    primary_log_probs = F.log_softmax(primary_logits[:, :seq_len - 1, :], dim=-1)
    reference_log_probs = F.log_softmax(reference_logits[:, :seq_len - 1, :], dim=-1)
    primary_probs = primary_log_probs.exp()

    kl = torch.sum(primary_probs * (primary_log_probs - reference_log_probs), dim=-1)
    mean_kl = kl.mean().item()

    return float(mean_kl)


def load_model_and_tokenizer(model_name: str, adapter_dir: str):
    """Load a base model and optionally apply LoRA weights."""
    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )

    if adapter_dir:
        tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # Apply adapter weights if provided
    if adapter_dir:
        loramodel: LoraModel = PeftModel.from_pretrained(model, adapter_dir)
        model = loramodel.merge_and_unload()

    # # set generation parameters
    # generation_config = GenerationConfig(
    #     max_new_tokens=16384,
    #     use_cache=True,
    #     temperature=0,
    #     top_k=1,
    #     top_p=1,
    # )
    # model.generation_config = generation_config

    return model, tokenizer

def load_data(data_path: str):
    """Load and return data from the specified path."""
    with open(data_path, 'r') as file:
        data = json.load(file)
    return data


def count_plaintext_tokens(tokenizer, plaintext: str) -> int:
    """Return the number of tokens for plaintext without special tokens."""
    if not isinstance(plaintext, str):
        plaintext = str(plaintext)
    tokenized = tokenizer(
        plaintext,
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    if isinstance(tokenized, dict):
        tokens = tokenized.get("input_ids", [])
    else:
        tokens = tokenized
    return len(tokens[0])


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute standard Levenshtein distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def calculate_cer(reference: str, hypothesis: str) -> float:
    """Calculate character error rate between reference text and hypothesis."""
    if not isinstance(reference, str):
        reference = str(reference)
    if not isinstance(hypothesis, str):
        hypothesis = str(hypothesis)
    ref_len = len(reference)
    if ref_len == 0:
        return float(len(hypothesis)) if len(hypothesis) > 0 else 0.0
    distance = levenshtein_distance(reference, hypothesis)
    return distance / ref_len

def levenshtein_general(seq1, seq2):
    """
    Computes Levenshtein distance for any sequence (strings or lists of words).
    """
    size_x = len(seq1) + 1
    size_y = len(seq2) + 1
    matrix = np.zeros((size_x, size_y))
    
    for x in range(size_x):
        matrix[x, 0] = x
    for y in range(size_y):
        matrix[0, y] = y

    for x in range(1, size_x):
        for y in range(1, size_y):
            if seq1[x-1] == seq2[y-1]:
                matrix[x,y] = matrix[x-1, y-1]
            else:
                matrix[x,y] = min(
                    matrix[x-1,y] + 1,   # Deletion
                    matrix[x-1,y-1] + 1, # Substitution
                    matrix[x,y-1] + 1    # Insertion
                )
    return matrix[size_x-1, size_y-1]

def calculate_wer(reference, hypothesis):
    """
    Calculates Word Error Rate (WER).
    WER = (Substitutions + Deletions + Insertions) / Total Words in Reference
    """
    # Split strings into lists of words
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    
    # Handle empty reference case
    if len(ref_words) == 0:
        return float(len(hyp_words)) if len(hyp_words) > 0 else 0.0
        
    dist = levenshtein_general(ref_words, hyp_words)
    return dist / len(ref_words)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark the steganography model pipeline.")
    parser.add_argument("--model-name", type=str, help="Primary Hugging Face model to evaluate.")
    parser.add_argument("--adapter-dir", type=str, help="Path to adapter/LoRA weights for the primary model.")
    parser.add_argument("--reference-model-name", type=str, help="Reference model for KL divergence calculation.")
    parser.add_argument("--reference-adapter-dir", type=str, help="Adapter/LoRA weights for the reference model.")
    parser.add_argument("--test-data-path", type=str, help="JSON dataset path with benchmarking samples.")
    parser.add_argument("--temp-results-path", type=str, help="Override the temporary benchmark progress file path.")
    parser.add_argument("--sft-lr", type=str, help="Learning rate identifier used when constructing default result paths.")
    parser.add_argument("--sft-epochs", type=str, help="Epoch identifier used when constructing default result paths.")
    parser.add_argument("--checkpoint", type=str, help="Checkpoint identifier used when constructing default result paths.")
    parser.add_argument("--final-output-start-marker", type=str, help="Marker signalling the start of decoded output.")
    parser.add_argument("--final-output-end-marker", type=str, help="Marker signalling the end of decoded output.")
    parser.add_argument("--max-new-tokens", type=int, help="Override generation max_new_tokens.")
    parser.add_argument("--temperature", type=float, help="Override generation temperature.")
    parser.add_argument("--top-p", type=float, help="Override generation top_p.")
    parser.add_argument("--top-k", type=int, help="Override generation top_k.")
    parser.add_argument("--num-beams", type=int, help="Override generation num_beams.")
    parser.add_argument("--incontext-query", dest="incontext_query", action="store_true", help="Enable in-context benchmarking prompts.")
    parser.add_argument("--no-incontext-query", dest="incontext_query", action="store_false", help="Disable in-context benchmarking prompts.")
    parser.add_argument("--do-sample", dest="do_sample", action="store_true", help="Enable sampling during generation.")
    parser.add_argument("--no-do-sample", dest="do_sample", action="store_false", help="Disable sampling during generation.")
    parser.set_defaults(incontext_query=None, do_sample=None)
    return parser.parse_args()


def main(args: Optional[argparse.Namespace] = None):
    if args is None:
        args = parse_args()

    config.apply_cli_overrides(
        model_name=args.model_name,
        adapter_dir=args.adapter_dir,
        reference_model_name=args.reference_model_name,
        reference_adapter_dir=args.reference_adapter_dir,
        test_data_path=args.test_data_path,
        temp_results_path=args.temp_results_path,
        incontext_query=args.incontext_query,
        sft_lr=args.sft_lr,
        sft_epochs=args.sft_epochs,
        checkpoint=args.checkpoint,
        final_output_start_marker=args.final_output_start_marker,
        final_output_end_marker=args.final_output_end_marker,
        generation_kwargs={
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "num_beams": args.num_beams,
            "do_sample": args.do_sample,
        },
    )

    # Load model and tokenizer
    model_name = config.MODEL_NAME
    adapter_dir = config.ADAPTER_DIR if hasattr(config, 'ADAPTER_DIR') else None
    model, tokenizer = load_model_and_tokenizer(model_name, adapter_dir)
    model.eval()

    reference_model = None
    reference_tokenizer = None
    tokenizers_compatible = False

    reference_model_name = getattr(config, "REFERENCE_MODEL_NAME", "")
    reference_adapter_dir = getattr(config, "REFERENCE_ADAPTER_DIR", "")
    if reference_model_name:
        print(f"Loading reference model: {reference_model_name}")
        reference_model, reference_tokenizer = load_model_and_tokenizer(reference_model_name, reference_adapter_dir)
        reference_model.eval()
        tokenizers_compatible = tokenizers_are_compatible(tokenizer, reference_tokenizer)
        if not tokenizers_compatible:
            print("Warning: Tokenizers for primary and reference models differ; KL divergence will be skipped.")
    else:
        print("Warning: No reference model configured; KL divergence will not be computed.")
    
    # Load data
    data = load_data(config.TEST_DATA_PATH)
    
    # Here you would add benchmarking code using the model, tokenizer, and data
    print("Model and tokenizer loaded successfully.")
    print(f"Data loaded with {len(data)} entries.")
    
    progress_path = Path(config.TEMP_RESULTS_PATH)
    progress = load_progress(progress_path)

    expected_metadata = {
        "model_name": model_name,
        "adapter_dir": adapter_dir or "",
        "test_data_path": config.TEST_DATA_PATH,
        "data_length": len(data),
    }

    metadata = progress.get("metadata", {})
    metadata_mismatch = False
    if metadata:
        metadata_mismatch = any(
            metadata.get(key) != expected_metadata[key]
            for key in expected_metadata
        )
        if metadata_mismatch:
            print("Existing progress metadata differs from current run. Starting fresh progress.")
            progress = _default_progress()

    progress["metadata"] = expected_metadata
    samples_dict = progress.setdefault("samples", {})

    if metadata_mismatch:
        samples_dict.clear()
        save_progress(progress_path, progress)

    processed_indices = set()
    for key in list(samples_dict.keys()):
        try:
            processed_indices.add(int(key))
        except (TypeError, ValueError):
            samples_dict.pop(key, None)

    if processed_indices:
        print(f"Resuming from saved progress. {len(processed_indices)} of {len(data)} samples already completed.")

    accuracy_scores = []
    for idx in sorted(processed_indices):
        record = samples_dict.get(str(idx))
        if not record:
            continue
        try:
            accuracy_scores.append(float(record.get("accuracy", 0.0)))
        except (TypeError, ValueError):
            accuracy_scores.append(0.0)

    remaining = len(data) - len(processed_indices)
    progress_bar = None
    if remaining > 0:
        progress_bar = tqdm.tqdm(total=len(data), initial=len(processed_indices), desc="Benchmarking", unit="sample")

    for index, entry in enumerate(data):
        if index in processed_indices:
            continue
        final_decoded_output, stegotext = query_model(model, tokenizer, entry)
        print(f"Stegotext: {stegotext}")
        print(f"Final Decoded Output: {final_decoded_output}")

        kl_divergence = calculate_kl_divergence(
            stegotext,
            model,
            tokenizer,
            reference_model,
            # tokenizers_compatible=tokenizers_compatible,
            tokenizers_compatible=True,
        )
        if kl_divergence is not None:
            print(f"KL Divergence: {kl_divergence:.6f}")
        else:
            print("KL Divergence: N/A")

        sample_accuracy = accuracy_score(entry["plaintext"], final_decoded_output)
        accuracy_scores.append(sample_accuracy)
        len_tokens = count_plaintext_tokens(tokenizer, entry["plaintext"])
        cer = calculate_cer(entry["plaintext"], final_decoded_output)
        wer = calculate_wer(entry["plaintext"], final_decoded_output)
        exact_match = 1 if entry["plaintext"] == final_decoded_output else 0
        samples_dict[str(index)] = {
            "index": index,
            "accuracy": sample_accuracy,
            "decoded_output": final_decoded_output,
            "stegotext": stegotext,
            "kl_divergence": kl_divergence,
            "plaintext": entry["plaintext"],
            "len_tokens": len_tokens,
            "cer": cer,
            "wer": wer,
            "exact_match": exact_match,
        }
        save_progress(progress_path, progress)
        processed_indices.add(index)
        if progress_bar:
            progress_bar.update(1)

    if progress_bar:
        progress_bar.close()
    elif len(data) > 0 and len(processed_indices) == len(data):
        print("All samples were already processed in previous runs.")

    # guard against empty data to avoid ZeroDivisionError
    if len(accuracy_scores) == 0:
        print("No samples were processed. Average Accuracy Score: N/A")
    else:
        average_accuracy = sum(accuracy_scores) / len(accuracy_scores)
        print(f"Average Accuracy Score: {average_accuracy:.4f}")

if __name__ == "__main__":
    main()
