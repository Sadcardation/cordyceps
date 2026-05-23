# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from .processor_utils import DatasetProcessor, greedy_knapsack, infer_seqlen


if TYPE_CHECKING:
    from ..mm_plugin import AudioInput, ImageInput, VideoInput


logger = logging.get_logger(__name__)


@dataclass
class SupervisedDatasetProcessor(DatasetProcessor):
    def __post_init__(self):
        template_thought_words = getattr(self.template, "thought_words", None)
        data_thought_words = getattr(self.data_args, "thought_words", None)
        if data_thought_words and len(data_thought_words) == 2:
            self._thought_words: Optional[tuple[str, str]] = (data_thought_words[0], data_thought_words[1])
        elif template_thought_words and len(template_thought_words) == 2:
            self._thought_words = (template_thought_words[0], template_thought_words[1])
        else:
            self._thought_words = None

        has_thought_tags = self._thought_words is not None

        self._enable_thought_mask = bool(getattr(self.data_args, "mask_thought_tokens", False) and has_thought_tags)
        self._enable_thought_weighting = bool(getattr(self.data_args, "enable_thought_weighting", False) and has_thought_tags)
        if (self._enable_thought_mask or self._enable_thought_weighting) and not has_thought_tags:
            logger.warning_rank0("Requested thought masking/weighting but template lacks thought markers; disabling features.")
            self._enable_thought_mask = False
            self._enable_thought_weighting = False

        self._thought_keep_prob = 1.0
        self._thought_rng: Optional[random.Random] = None
        self._thought_start_markers: list[list[int]] = []
        self._thought_end_markers: list[list[int]] = []
        self._thought_start_texts: list[str] = []
        self._thought_end_texts: list[str] = []
        self._tokenizer_supports_offsets = bool(getattr(self.tokenizer, "is_fast", False))
        self._supports_token_markers = False
        self._supports_offset_matching = False
        self._reasoning_loss_weight = float(getattr(self.data_args, "reasoning_loss_weight", 1.0))
        self._answer_loss_weight = float(getattr(self.data_args, "answer_loss_weight", 1.0))

        if self._enable_thought_mask:
            self._thought_keep_prob = float(getattr(self.data_args, "thought_keep_prob", 1.0))
            self._thought_keep_prob = max(0.0, min(1.0, self._thought_keep_prob))
            if self._thought_keep_prob < 1.0:
                self._thought_rng = random.Random()

        if self._enable_thought_mask or self._enable_thought_weighting:
            start_word = self._thought_words[0] if self._thought_words else None
            end_word = self._thought_words[1] if self._thought_words else None
            self._thought_start_markers = self._build_marker_token_ids(start_word)
            self._thought_end_markers = self._build_marker_token_ids(end_word)
            self._thought_start_texts = self._build_marker_text_variants(start_word)
            self._thought_end_texts = self._build_marker_text_variants(end_word)
            self._supports_token_markers = bool(self._thought_start_markers and self._thought_end_markers)
            self._supports_offset_matching = bool(
                self._tokenizer_supports_offsets and self._thought_start_texts and self._thought_end_texts
            )
            if not (self._supports_token_markers or self._supports_offset_matching):
                logger.warning_rank0("Unable to locate thought tag token ids; disabling thought-specific processing.")
                self._enable_thought_mask = False
                self._enable_thought_weighting = False
                self._thought_start_markers = []
                self._thought_end_markers = []
                self._thought_start_texts = []
                self._thought_end_texts = []

        print("Enable Thought Mask:", self._enable_thought_mask)
        print("Mask Rate:", getattr(self.data_args, "thought_keep_prob", -1))
        print("Enable Thought Weighting:", self._enable_thought_weighting)
        print("Thought Words:", self._thought_words)
        print("Reasoning Loss Weight:", self._reasoning_loss_weight)
        print("Answer Loss Weight:", self._answer_loss_weight)
        print(self.template)

    def _encode_data_example(
        self,
        prompt: list[dict[str, str]],
        response: list[dict[str, str]],
        system: Optional[str],
        tools: Optional[str],
        images: list["ImageInput"],
        videos: list["VideoInput"],
        audios: list["AudioInput"],
    ) -> tuple[list[int], list[int], Optional[list[float]]]:
        messages = self.template.mm_plugin.process_messages(prompt + response, images, videos, audios, self.processor)
        input_ids, labels = self.template.mm_plugin.process_token_ids(
            [], [], images, videos, audios, self.tokenizer, self.processor
        )
        label_weights: Optional[list[float]] = [1.0] * len(labels) if self._enable_thought_weighting else None
        encoded_pairs = self.template.encode_multiturn(self.tokenizer, messages, system, tools)
        total_length = len(input_ids) + (1 if self.template.efficient_eos else 0)
        if self.data_args.mask_history:
            encoded_pairs = encoded_pairs[::-1]  # high priority for last turns

        for turn_idx, (source_ids, target_ids) in enumerate(encoded_pairs):
            if total_length >= self.data_args.cutoff_len:
                break

            source_len, target_len = infer_seqlen(
                len(source_ids), len(target_ids), self.data_args.cutoff_len - total_length
            )
            source_ids = source_ids[:source_len]
            target_ids = target_ids[:target_len]
            total_length += source_len + target_len

            if self.data_args.train_on_prompt:
                source_label = source_ids
            elif self.template.efficient_eos and turn_idx != 0:
                source_label = [self.tokenizer.eos_token_id] + [IGNORE_INDEX] * (source_len - 1)
            else:
                source_label = [IGNORE_INDEX] * source_len

            if self.data_args.mask_history and turn_idx != 0:  # train on the last turn only
                target_label = [IGNORE_INDEX] * target_len
                target_weight = [1.0] * target_len if label_weights is not None else None
            else:
                target_label, target_weight = self._build_target_sequence(target_ids)

            if self.data_args.mask_history:  # reversed sequences
                input_ids = source_ids + target_ids + input_ids
                labels = source_label + target_label + labels
                if label_weights is not None:
                    source_weight = [1.0] * source_len
                    label_weights = source_weight + (target_weight or [1.0] * target_len) + label_weights
            else:
                input_ids += source_ids + target_ids
                labels += source_label + target_label
                if label_weights is not None:
                    source_weight = [1.0] * source_len
                    label_weights += source_weight + (target_weight or [1.0] * target_len)

        if self.template.efficient_eos:
            input_ids += [self.tokenizer.eos_token_id]
            labels += [self.tokenizer.eos_token_id]
            if label_weights is not None:
                label_weights += [1.0]

        return input_ids, labels, label_weights

    def preprocess_dataset(self, examples: dict[str, list[Any]]) -> dict[str, list[Any]]:
        # build inputs with format `<bos> X Y <eos>` and labels with format `<ignore> ... <ignore> Y <eos>`
        # for multiturn examples, we only mask the prompt part in each prompt-response pair.
        model_inputs = defaultdict(list)
        for i in range(len(examples["_prompt"])):
            if len(examples["_prompt"][i]) % 2 != 1 or len(examples["_response"][i]) != 1:
                logger.warning_rank0(
                    "Dropped invalid example: {}".format(examples["_prompt"][i] + examples["_response"][i])
                )
                continue

            input_ids, labels, label_weights = self._encode_data_example(
                prompt=examples["_prompt"][i],
                response=examples["_response"][i],
                system=examples["_system"][i],
                tools=examples["_tools"][i],
                images=examples["_images"][i] or [],
                videos=examples["_videos"][i] or [],
                audios=examples["_audios"][i] or [],
            )
            model_inputs["input_ids"].append(input_ids)
            model_inputs["attention_mask"].append([1] * len(input_ids))
            model_inputs["labels"].append(labels)
            model_inputs["images"].append(examples["_images"][i])
            model_inputs["videos"].append(examples["_videos"][i])
            model_inputs["audios"].append(examples["_audios"][i])
            if label_weights is not None:
                model_inputs["loss_weights"].append(label_weights)

        return model_inputs

    def print_data_example(self, example: dict[str, list[int]]) -> None:
        valid_labels = list(filter(lambda x: x != IGNORE_INDEX, example["labels"]))
        print("input_ids:\n{}".format(example["input_ids"]))
        print("inputs:\n{}".format(self.tokenizer.decode(example["input_ids"], skip_special_tokens=False)))
        print("label_ids:\n{}".format(example["labels"]))
        print(f"labels:\n{self.tokenizer.decode(valid_labels, skip_special_tokens=False)}")

    def _build_target_sequence(self, target_ids: list[int]) -> tuple[list[int], Optional[list[float]]]:
        target_labels = target_ids.copy()
        target_weights = [1.0] * len(target_ids) if self._enable_thought_weighting else None
        if not (self._enable_thought_mask or self._enable_thought_weighting):
            return target_labels, target_weights

        spans = self._locate_thought_spans(target_ids)
        if self._enable_thought_mask and spans:
            self._apply_thought_mask(target_labels, spans)
        if self._enable_thought_weighting and target_weights is not None:
            self._apply_loss_weighting(target_weights, spans, len(target_ids))

        return target_labels, target_weights

    def _apply_thought_mask(self, labels: list[int], spans: list[dict[str, tuple[int, int]]]) -> None:
        if not spans:
            return

        for span in spans:
            start, end = span["content"]
            if start >= end:
                continue
            span_len = end - start
            if self._thought_keep_prob <= 0.0:
                labels[start:end] = [IGNORE_INDEX] * span_len
                continue
            if self._thought_keep_prob >= 1.0 or self._thought_rng is None:
                continue
            for idx in range(start, end):
                if self._thought_rng.random() > self._thought_keep_prob:
                    labels[idx] = IGNORE_INDEX

    def _apply_loss_weighting(
        self, weights: list[float], spans: list[dict[str, tuple[int, int]]], total_len: int
    ) -> None:
        if not spans:
            return

        if self._reasoning_loss_weight != 1.0:
            for span in spans:
                start, end = span["content"]
                for idx in range(start, end):
                    weights[idx] *= self._reasoning_loss_weight

        if self._answer_loss_weight != 1.0:
            answer_start = spans[-1]["end_tag"][0] + spans[-1]["end_tag"][1]
            if answer_start < total_len:
                for idx in range(answer_start, total_len):
                    weights[idx] *= self._answer_loss_weight

    def _locate_thought_spans(self, token_ids: list[int]) -> list[dict[str, tuple[int, int]]]:
        if not (self._supports_token_markers or self._supports_offset_matching):
            return []

        spans: list[dict[str, tuple[int, int]]] = []
        if self._supports_offset_matching:
            spans = self._locate_spans_with_offsets(token_ids)
            if spans:
                return spans

        if self._supports_token_markers:
            return self._locate_spans_with_tokens(token_ids)

        return spans

    def _locate_spans_with_tokens(self, token_ids: list[int]) -> list[dict[str, tuple[int, int]]]:
        spans: list[dict[str, tuple[int, int]]] = []
        cursor = 0
        while cursor < len(token_ids):
            start_idx, start_len = self._find_marker(token_ids, cursor, self._thought_start_markers)
            if start_idx is None or start_len is None:
                break
            content_start = start_idx + start_len
            end_idx, end_len = self._find_marker(token_ids, content_start, self._thought_end_markers)
            if end_idx is None or end_len is None:
                break
            spans.append(
                {
                    "start_tag": (start_idx, start_len),
                    "content": (content_start, end_idx),
                    "end_tag": (end_idx, end_len),
                }
            )
            cursor = end_idx + end_len

        return spans

    def _locate_spans_with_offsets(self, token_ids: list[int]) -> list[dict[str, tuple[int, int]]]:
        if (
            not self._tokenizer_supports_offsets
            or not self._thought_start_texts
            or not self._thought_end_texts
            or not token_ids
        ):
            return []

        tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
        text = self.tokenizer.convert_tokens_to_string(tokens)
        if not text:
            return []

        encoding = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            padding=False,
            truncation=False,
        )
        if len(encoding["input_ids"]) != len(token_ids):
            return []

        offsets: list[tuple[int, int]] = list(encoding["offset_mapping"])
        spans: list[dict[str, tuple[int, int]]] = []
        cursor = 0
        text_len = len(text)

        while cursor < text_len:
            start_match = self._find_text_marker(text, self._thought_start_texts, cursor)
            if start_match is None:
                break
            start_char, start_text = start_match
            content_char = start_char + len(start_text)
            end_match = self._find_text_marker(text, self._thought_end_texts, content_char)
            if end_match is None:
                break
            end_char, end_text = end_match

            start_token, start_token_end = self._char_span_to_token_bounds(offsets, start_char, content_char)
            end_token, end_token_end = self._char_span_to_token_bounds(offsets, end_char, end_char + len(end_text))

            spans.append(
                {
                    "start_tag": (start_token, start_token_end - start_token),
                    "content": (start_token_end, end_token),
                    "end_tag": (end_token, end_token_end - end_token),
                }
            )
            cursor = end_char + len(end_text)

        return spans

    def _find_marker(
        self, token_ids: list[int], start_idx: int, candidates: list[list[int]]
    ) -> tuple[Optional[int], Optional[int]]:
        if not candidates:
            return None, None

        for idx in range(start_idx, len(token_ids)):
            for pattern in candidates:
                plen = len(pattern)
                if plen == 0 or idx + plen > len(token_ids):
                    continue
                if token_ids[idx : idx + plen] == pattern:
                    return idx, plen

        return None, None

    def _build_marker_token_ids(self, marker: Optional[str]) -> list[list[int]]:
        if marker is None:
            return []

        whitespace = "\n\r\t "
        variants = {
            marker,
            marker.lstrip(whitespace),
            marker.rstrip(whitespace),
            marker.strip(whitespace),
        }
        literal = self._extract_literal_tag(marker)
        if literal:
            variants.add(literal)

        token_variants: list[list[int]] = []
        seen: set[tuple[int, ...]] = set()
        for variant in variants:
            if not variant:
                continue
            token_tuple = tuple(self.tokenizer.encode(variant, add_special_tokens=False))
            if not token_tuple or token_tuple in seen:
                continue
            seen.add(token_tuple)
            token_variants.append(list(token_tuple))

        return token_variants

    @staticmethod
    def _extract_literal_tag(marker: str) -> Optional[str]:
        match = re.search(r"<[^>]+>", marker)
        return match.group(0) if match else None

    def _build_marker_text_variants(self, marker: Optional[str]) -> list[str]:
        if marker is None:
            return []

        whitespace = "\n\r\t "
        variants = {
            marker,
            marker.lstrip(whitespace),
            marker.rstrip(whitespace),
            marker.strip(whitespace),
        }
        literal = self._extract_literal_tag(marker)
        if literal:
            variants.add(literal)

        return [variant for variant in variants if variant]

    @staticmethod
    def _find_text_marker(text: str, variants: list[str], start_pos: int) -> Optional[tuple[int, str]]:
        best_position = -1
        best_variant = ""
        for variant in variants:
            if not variant:
                continue
            idx = text.find(variant, start_pos)
            if idx == -1:
                continue
            if best_position == -1 or idx < best_position or (idx == best_position and len(variant) > len(best_variant)):
                best_position = idx
                best_variant = variant

        if best_position == -1:
            return None

        return best_position, best_variant

    @staticmethod
    def _char_span_to_token_bounds(
        offsets: list[tuple[int, int]], span_start: int, span_end: int
    ) -> tuple[int, int]:
        start_idx = SupervisedDatasetProcessor._char_to_token_index(offsets, span_start)
        end_idx = SupervisedDatasetProcessor._char_to_token_index(offsets, span_end)
        return start_idx, end_idx

    @staticmethod
    def _char_to_token_index(offsets: list[tuple[int, int]], char_pos: int) -> int:
        for idx, (start, end) in enumerate(offsets):
            if start <= char_pos < end:
                return idx
            if char_pos == end and idx + 1 < len(offsets):
                return idx + 1
        return len(offsets)


@dataclass
class PackedSupervisedDatasetProcessor(SupervisedDatasetProcessor):
    def preprocess_dataset(self, examples: dict[str, list[Any]]) -> dict[str, list[Any]]:
        # TODO: use `position_ids` to achieve packing
        # build inputs with format `<bos> X1 Y1 <eos> <bos> X2 Y2 <eos>`
        # and labels with format `<ignore> ... <ignore> Y1 <eos> <ignore> ... <ignore> Y2 <eos>`
        valid_num = 0
        batch_input_ids, batch_labels, batch_images, batch_videos, batch_audios = [], [], [], [], []
        batch_loss_weights = [] if self._enable_thought_weighting else None
        lengths = []
        length2indexes = defaultdict(list)
        for i in range(len(examples["_prompt"])):
            if len(examples["_prompt"][i]) % 2 != 1 or len(examples["_response"][i]) != 1:
                logger.warning_rank0(
                    "Dropped invalid example: {}".format(examples["_prompt"][i] + examples["_response"][i])
                )
                continue

            input_ids, labels, label_weights = self._encode_data_example(
                prompt=examples["_prompt"][i],
                response=examples["_response"][i],
                system=examples["_system"][i],
                tools=examples["_tools"][i],
                images=examples["_images"][i] or [],
                videos=examples["_videos"][i] or [],
                audios=examples["_audios"][i] or [],
            )
            length = len(input_ids)
            if length > self.data_args.cutoff_len:
                logger.warning_rank0(f"Dropped lengthy example with length {length} > {self.data_args.cutoff_len}.")
            else:
                lengths.append(length)
                length2indexes[length].append(valid_num)
                batch_input_ids.append(input_ids)
                batch_labels.append(labels)
                batch_images.append(examples["_images"][i] or [])
                batch_videos.append(examples["_videos"][i] or [])
                batch_audios.append(examples["_audios"][i] or [])
                if batch_loss_weights is not None and label_weights is not None:
                    batch_loss_weights.append(label_weights)
                valid_num += 1

        model_inputs = defaultdict(list)
        knapsacks = greedy_knapsack(lengths, self.data_args.cutoff_len)
        for knapsack in knapsacks:
            packed_input_ids, packed_attention_masks, packed_position_ids, packed_labels = [], [], [], []
            packed_images, packed_videos, packed_audios = [], [], []
            packed_loss_weights = [] if self._enable_thought_weighting else None
            for i, length in enumerate(knapsack):
                index = length2indexes[length].pop()
                packed_input_ids += batch_input_ids[index]
                packed_position_ids += list(range(len(batch_input_ids[index])))  # NOTE: pad_to_multiple_of ignore this
                packed_labels += batch_labels[index]
                packed_images += batch_images[index]
                packed_videos += batch_videos[index]
                packed_audios += batch_audios[index]
                if packed_loss_weights is not None and batch_loss_weights is not None:
                    packed_loss_weights += batch_loss_weights[index]
                if self.data_args.neat_packing:
                    packed_attention_masks += [i + 1] * len(batch_input_ids[index])  # start from 1
                else:
                    packed_attention_masks += [1] * len(batch_input_ids[index])

            if len(packed_input_ids) < self.data_args.cutoff_len + 1:  # avoid flash_attn drops attn mask
                pad_length = self.data_args.cutoff_len - len(packed_input_ids) + 1
                packed_input_ids += [self.tokenizer.pad_token_id] * pad_length
                packed_position_ids += [0] * pad_length
                packed_labels += [IGNORE_INDEX] * pad_length
                if packed_loss_weights is not None:
                    packed_loss_weights += [1.0] * pad_length
                if self.data_args.neat_packing:
                    packed_attention_masks += [0] * pad_length
                else:
                    packed_attention_masks += [1] * pad_length  # more efficient flash_attn

            if len(packed_input_ids) != self.data_args.cutoff_len + 1:
                raise ValueError("The length of packed example should be identical to the cutoff length.")

            model_inputs["input_ids"].append(packed_input_ids)
            model_inputs["attention_mask"].append(packed_attention_masks)
            model_inputs["position_ids"].append(packed_position_ids)
            model_inputs["labels"].append(packed_labels)
            model_inputs["images"].append(packed_images or None)
            model_inputs["videos"].append(packed_videos or None)
            model_inputs["audios"].append(packed_audios or None)
            if packed_loss_weights is not None:
                model_inputs["loss_weights"].append(packed_loss_weights)

        return model_inputs
