# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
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

import copy
import json
import os
from types import MethodType
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Seq2SeqTrainer
from typing_extensions import override

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from ...extras.packages import is_transformers_version_greater_than
from ..callbacks import SaveProcessorCallback
from ..fp8_utils import configure_fp8_environment, verify_fp8_status
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import PreTrainedTokenizer, ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments, ModelArguments


logger = logging.get_logger(__name__)


class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    r"""Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE."""

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        model_args: Optional["ModelArguments"] = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        # Configure FP8 environment if enabled
        if model_args is not None and model_args.fp8:
            configure_fp8_environment(model_args)
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")
        else:
            self.processing_class: PreTrainedTokenizer = kwargs.get("tokenizer")

        self.kl_loss_coef = getattr(finetuning_args, "sft_kl_coef", 0.0)
        reference_model = None
        if self.kl_loss_coef > 0.0:
            base_model = kwargs.get("model")
            if base_model is None:
                raise ValueError("Model is required when using KL divergence regularization.")
            reference_model = copy.deepcopy(base_model)
            reference_model.eval()
            for param in reference_model.parameters():
                param.requires_grad_(False)

        super().__init__(**kwargs)
        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args
        self._total_sft_loss_scalar: float = 0.0
        self._total_kl_loss_scalar: float = 0.0
        self._sft_loss_steps: int = 0
        self._kl_loss_steps: int = 0

        self._per_device_train_batch_size = getattr(finetuning_args, "per_device_train_batch_size", 1)

        if gen_kwargs is not None:
            # https://github.com/huggingface/transformers/blob/v4.45.0/src/transformers/trainer_seq2seq.py#L287
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        self.ref_model = None
        if reference_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = self._prepare_deepspeed(reference_model)
            else:
                self.ref_model = self.accelerator.prepare_model(reference_model, evaluation_mode=True)
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad_(False)

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        if finetuning_args.use_dft_loss:
            from ..trainer_utils import dft_loss_func

            self.compute_loss_func = dft_loss_func

        # Verify FP8 status after trainer initialization (accelerator should be available)
        if model_args is not None and model_args.fp8 and hasattr(self, "accelerator"):
            verify_fp8_status(self.accelerator, model_args)

        self._cached_loss_weights: Optional["torch.Tensor"] = None

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler(*args, **kwargs)

    @override
    def compute_loss(self, model, inputs, return_outputs: bool = False, *args, **kwargs):
        loss_weights = inputs.pop("loss_weights", None)
        if loss_weights is None and self._cached_loss_weights is not None:
            loss_weights = self._cached_loss_weights
            self._cached_loss_weights = None
        labels = inputs.get("labels")
        use_weighted_loss = loss_weights is not None

        # torch.set_printoptions(profile="full")
        # print(list(labels)[1])
        # print(list(loss_weights)[1])
        # assert False

        if not use_weighted_loss:
            loss, outputs = super().compute_loss(model, inputs, return_outputs=True, *args, **kwargs)
            sft_loss = loss.detach()
        else:
            if labels is None:
                raise ValueError("Labels are required when applying loss weighting.")
            if self.label_smoother is not None:
                raise ValueError("Label smoothing is incompatible with per-token loss weighting.")
            if getattr(self, "compute_loss_func", None):
                raise ValueError("Custom compute_loss_func is incompatible with per-token loss weighting.")

            outputs = model(**inputs)
            logits = getattr(outputs, "logits", None)
            if logits is None:
                raise ValueError("Model outputs do not contain logits required for loss weighting.")

            loss = self._compute_weighted_language_model_loss(logits, labels, loss_weights)
            sft_loss = loss.detach()

        kl_loss = None

        if (
            model.training
            and self.kl_loss_coef > 0.0
            and self.ref_model is not None
            and labels is not None
        ):
            ref_inputs = {k: v for k, v in inputs.items() if k != "labels"}
            with torch.no_grad():
                ref_outputs = self.ref_model(**ref_inputs)

            kl_loss = self._compute_token_kl(outputs.logits, ref_outputs.logits, labels)
            loss = loss + self.kl_loss_coef * kl_loss

        if model.training:
            self._total_sft_loss_scalar += sft_loss.item()
            self._sft_loss_steps += 1
            if self.kl_loss_coef > 0.0:
                if kl_loss is not None:
                    self._total_kl_loss_scalar += kl_loss.detach().item()
                    self._kl_loss_steps += 1

        if not return_outputs:
            return loss

        if hasattr(outputs, "logits"):
            setattr(outputs, "kl_loss", kl_loss)
            setattr(outputs, "sft_loss", sft_loss)

        return loss, outputs

    def _compute_weighted_language_model_loss(
        self, logits: "torch.Tensor", labels: "torch.Tensor", weights: Union["torch.Tensor", Any]
    ) -> "torch.Tensor":
        if not torch.is_tensor(weights):
            weights = torch.tensor(weights)

        weights = weights.to(device=logits.device, dtype=logits.dtype)
        if self.model.config.is_encoder_decoder:
            vocab_size = logits.size(-1)
            losses = F.cross_entropy(
                logits.view(-1, vocab_size), labels.view(-1), reduction="none", ignore_index=IGNORE_INDEX
            )
            losses = losses.view_as(labels)
            flat_weights = weights.view_as(labels)
            valid_mask = labels.ne(IGNORE_INDEX).to(logits.dtype)
        else:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            shift_weights = weights[..., 1:].contiguous()
            vocab_size = shift_logits.size(-1)
            losses = F.cross_entropy(
                shift_logits.view(-1, vocab_size), shift_labels.view(-1), reduction="none", ignore_index=IGNORE_INDEX
            )
            losses = losses.view_as(shift_labels)
            flat_weights = shift_weights.view_as(shift_labels)
            valid_mask = shift_labels.ne(IGNORE_INDEX).to(logits.dtype)

        weighted_losses = losses * flat_weights
        denom = (flat_weights * valid_mask).sum().clamp_min(torch.finfo(logits.dtype).eps)
        return weighted_losses.sum() / denom

    def _compute_token_kl(self, policy_logits: "torch.Tensor", ref_logits: "torch.Tensor", labels: "torch.Tensor"):
        if labels is None:
            return policy_logits.new_zeros(())

        if self.model.config.is_encoder_decoder:
            return self._kl_for_seq2seq(policy_logits, ref_logits, labels)

        shift_labels = labels[..., 1:].contiguous()
        valid_mask = shift_labels.ne(IGNORE_INDEX)
        if not torch.any(valid_mask):
            return policy_logits.new_zeros(())

        policy_logits = policy_logits[..., :-1, :].contiguous()
        ref_logits = ref_logits[..., :-1, :].contiguous()
        policy_log_probs = F.log_softmax(policy_logits, dim=-1)
        ref_probs = F.softmax(ref_logits, dim=-1)
        token_kl = F.kl_div(policy_log_probs, ref_probs, reduction="none").sum(dim=-1)
        token_kl = token_kl * valid_mask
        normalizer = valid_mask.sum().clamp_min(1)
        return token_kl.sum() / normalizer

    def _kl_for_seq2seq(
        self, policy_logits: "torch.Tensor", ref_logits: "torch.Tensor", labels: "torch.Tensor"
    ) -> "torch.Tensor":
        valid_mask = labels.ne(IGNORE_INDEX)
        if not torch.any(valid_mask):
            return policy_logits.new_zeros(())

        policy_log_probs = F.log_softmax(policy_logits, dim=-1)
        ref_probs = F.softmax(ref_logits, dim=-1)
        token_kl = F.kl_div(policy_log_probs, ref_probs, reduction="none").sum(dim=-1)
        token_kl = token_kl * valid_mask
        normalizer = valid_mask.sum().clamp_min(1)
        return token_kl.sum() / normalizer

    @override
    def log(self, logs: dict[str, Any], start_time: Optional[float] = None) -> None:
        if self._sft_loss_steps > 0:
            # logs["sft_loss"] = self._total_sft_loss_scalar / self._sft_loss_steps
            logs["sft_loss"] = self._total_sft_loss_scalar / self._per_device_train_batch_size
        elif "loss" in logs:
            logs.setdefault("sft_loss", logs["loss"])

        if self.kl_loss_coef > 0.0 and self._kl_loss_steps > 0:
            # logs["kl_loss"] = self._total_kl_loss_scalar / self._kl_loss_steps
            logs["kl_loss"] = self._total_kl_loss_scalar / self._per_device_train_batch_size

        super().log(logs, start_time=start_time)

        if self._sft_loss_steps > 0:
            self._total_sft_loss_scalar = 0.0
            self._sft_loss_steps = 0

        if self._kl_loss_steps > 0:
            self._total_kl_loss_scalar = 0.0
            self._kl_loss_steps = 0

    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""Remove the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        cached_loss_weights = inputs.pop("loss_weights", None)
        if cached_loss_weights is not None:
            self._cached_loss_weights = cached_loss_weights

        if self.args.predict_with_generate:  # do not pass labels to model when generate
            labels = inputs.pop("labels", None)
        else:
            labels = inputs.get("labels")

        loss, generated_tokens, _ = super().prediction_step(
            model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )
        if cached_loss_weights is not None and self._cached_loss_weights is not None:
            self._cached_loss_weights = None

        if generated_tokens is not None and self.args.predict_with_generate:
            generated_tokens[:, : inputs["input_ids"].size(-1)] = self.processing_class.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        decoded_inputs = self.processing_class.batch_decode(dataset["input_ids"], skip_special_tokens=False)
        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for text, pred, label in zip(decoded_inputs, decoded_preds, decoded_labels):
                f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")
