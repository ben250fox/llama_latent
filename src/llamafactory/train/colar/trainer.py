from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F
from transformers import Trainer
from typing_extensions import override

from ...model.model_utils.latent_policy import LatentPolicy
from ...extras.packages import is_transformers_version_greater_than


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer
    from ...hparams import FinetuningArguments


class CustomCoLaRTrainer(Trainer):
    r"""Minimal CoLaR-style trainer with latent embedding modeling loss."""

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        tokenizer: "PreTrainedTokenizer",
        **kwargs,
    ) -> None:
        # Align with new HF Trainer API: prefer `processing_class` over `tokenizer`
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = tokenizer
        else:
            kwargs["tokenizer"] = tokenizer

        super().__init__(**kwargs)
        self.finetuning_args = finetuning_args
        # For backward compatibility in our own code, always have `processing_class`
        self.processing_class = getattr(self, "processing_class", tokenizer)

        hidden_size = getattr(self.model.config, "hidden_size", None) or getattr(
            getattr(self.model, "model", None).config, "hidden_size", None
        )
        if hidden_size is None:
            raise ValueError("Cannot infer model hidden_size for CoLaR latent policy.")

        self.latent_policy = LatentPolicy(
            feature_size=hidden_size,
            intermediate_size=self.finetuning_args.colar_lp_intermediate_size,
            deterministic=True,
        ).to(self.model.device, dtype=getattr(self.model, "dtype", torch.float32))

        self.embeddings = self.model.get_input_embeddings()
        if self.embeddings is None:
            raise ValueError("Model does not expose input embeddings, required for CoLaR.")

    @staticmethod
    def _get_position_ids(attention_mask: "torch.Tensor") -> "torch.Tensor":
        # position ids: cumulative positions for non-pad tokens, start from 0
        pos = torch.cumsum(attention_mask, dim=1) - 1
        pos = pos.clamp(min=0)
        return pos

    def _encode_text(self, text_list: list[str], padding_side: str, suffix: Optional[str] = None, prefix: Optional[str] = None):
        tokenizer = self.processing_class  # may be tokenizer or processor with tokenizer-like API
        orig_side = tokenizer.padding_side
        tokenizer.padding_side = padding_side
        if suffix:
            text_list = [t + suffix for t in text_list]
        if prefix:
            text_list = [prefix + t for t in text_list]
        encoded = tokenizer(
            text_list,
            add_special_tokens=False,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        tokenizer.padding_side = orig_side
        return encoded["input_ids"].to(self.model.device), encoded["attention_mask"].to(self.model.device)

    @staticmethod
    def _sample_indices_from_mask_3d(mask_3d: "torch.Tensor") -> "torch.Tensor":
        r"""Uniformly sample an index along the last dim for each (b, t) where mask==1. Shape: (B, T, R) -> (B, T, 1)."""
        bsz, tlen, r = mask_3d.shape
        flat = mask_3d.float().reshape(-1, r)
        sums = flat.sum(dim=-1, keepdim=True)
        # avoid zero-division; if sum==0, fallback to index 0
        probs = torch.where(sums > 0, flat / sums, torch.zeros_like(flat))
        # multinomial expects each row sums to 1; rows with zeros will be handled by fallback
        sampled = torch.zeros((flat.size(0), 1), dtype=torch.long, device=mask_3d.device)
        nonzero_rows = (sums.squeeze(-1) > 0)
        if nonzero_rows.any():
            sampled_nonzero = torch.multinomial(probs[nonzero_rows], num_samples=1, replacement=True)
            sampled[nonzero_rows] = sampled_nonzero
        return sampled.reshape(bsz, tlen, 1)

    @override
    def compute_loss(self, model, inputs, return_outputs=False, *args, **kwargs):
        # Inputs: strings packed by CoLaRDataCollator (processed if available)
        question: list[str] = inputs.get("question_proc", inputs["question"])
        steps: list[str] = inputs.get("steps_proc", inputs["steps"])
        answer: list[str] = inputs.get("answer_proc", inputs["answer"])
        bsz = len(question)
        tokenizer = self.processing_class
        data_dtype = getattr(self.embeddings.weight, "dtype", torch.float32)

        # Collect multimodal kwargs (if any) to forward to the model
        def _move_to_device(x):
            if torch.is_tensor(x):
                return x.to(self.model.device)
            if isinstance(x, list) and len(x) > 0 and torch.is_tensor(x[0]):
                return [t.to(self.model.device) for t in x]
            return x

        mm_kwargs = {}
        for k, v in inputs.items():
            if k in ("question", "steps", "answer"):
                continue
            if k in ("question_proc", "steps_proc", "answer_proc"):
                continue
            mm_kwargs[k] = _move_to_device(v)

        # Sample a compression factor r (shared across the batch, like original CoLaR)
        max_r = max(1, int(self.finetuning_args.colar_max_compression_factor))
        r = int(torch.randint(low=1, high=max_r + 1, size=(1,), device=self.model.device).item())
        replace_prob = float(getattr(self.finetuning_args, "colar_replace_r_with_auto_prob", 0.0))
        speed_text = []
        for _ in range(bsz):
            if torch.rand(1, device=self.model.device).item() < replace_prob:
                speed_text.append(self.finetuning_args.colar_speed_template.format(speed="auto"))
            else:
                speed_text.append(self.finetuning_args.colar_speed_template.format(speed=int(r)))

        # Encode segments
        q_ids, q_mask = self._encode_text(
            [q + s for q, s in zip(question, speed_text)],
            padding_side="left",
        )
        step_sep = self.finetuning_args.colar_thinking_separator
        s_ids, s_mask = self._encode_text(steps, padding_side="left", prefix=step_sep, suffix=step_sep)
        a_ids, a_mask = self._encode_text([a + tokenizer.eos_token for a in answer], padding_side="right")

        q_len = q_ids.size(1)
        a_len = a_ids.size(1)

        # r==1: use raw steps; r>1: compress steps by factor r (sum-then-mean per r-window, sample label inside window)
        if r == 1:
            # Embeddings path to align with original CoLaR
            q_emb = self.embeddings(q_ids)
            s_emb = self.embeddings(s_ids)
            a_emb = self.embeddings(a_ids)
            s_len = s_ids.size(1)

            inputs_embeds = torch.cat([q_emb, s_emb, a_emb], dim=1)
            attn_mask = torch.cat([q_mask, s_mask, a_mask], dim=1)
            position_ids = self._get_position_ids(attn_mask)

            labels = torch.cat([q_ids, s_ids, a_ids], dim=1).clone()
            labels[labels == tokenizer.pad_token_id] = -100
            labels[:, :q_len] = -100  # mask question tokens

        else:
            # Steps compression
            steps_pad_lengths = -(s_mask - 1).sum(dim=-1)  # number of left pads per sample
            n_extra_left_pad_length = (r - 1 - steps_pad_lengths % r) % r  # ensure first token at position k*r
            steps_length_left_padded = s_mask.shape[1] + n_extra_left_pad_length.max()
            min_right_pad_length = (r - steps_length_left_padded % r) % r  # make divisible by r

            all_steps_input_ids = []
            all_steps_attention_mask = []
            for b in range(bsz):
                l_length = int(n_extra_left_pad_length[b].item())
                r_length = int(min_right_pad_length + (r - 1 - (n_extra_left_pad_length[b] % r)).item())
                if r_length == r:
                    l_length += r
                    r_length = 0

                s_ids_b = s_ids[b]
                s_mask_b = s_mask[b]
                if l_length > 0:
                    s_ids_b = torch.cat(
                        [torch.full((l_length,), self.tokenizer.pad_token_id, dtype=s_ids_b.dtype, device=s_ids_b.device), s_ids_b]
                    )
                    s_mask_b = torch.cat([torch.zeros(l_length, dtype=s_mask_b.dtype, device=s_mask_b.device), s_mask_b])
                if r_length > 0:
                    s_ids_b = torch.cat(
                        [s_ids_b, torch.full((r_length,), self.tokenizer.pad_token_id, dtype=s_ids_b.dtype, device=s_ids_b.device)]
                    )
                    s_mask_b = torch.cat([s_mask_b, torch.zeros(r_length, dtype=s_mask_b.dtype, device=s_mask_b.device)])
                all_steps_input_ids.append(s_ids_b)
                all_steps_attention_mask.append(s_mask_b)

            padded_steps_input_ids = torch.stack(all_steps_input_ids, dim=0)
            padded_steps_attention_mask = torch.stack(all_steps_attention_mask, dim=0)
            padded_steps_inputs_embeds = self.embeddings(padded_steps_input_ids)
            mask_embed = padded_steps_attention_mask.unsqueeze(-1).to(data_dtype)
            padded_steps_inputs_embeds = padded_steps_inputs_embeds * mask_embed

            padded_steps_length = padded_steps_inputs_embeds.shape[1]
            compressed_steps_length = padded_steps_length // r
            # sum per r-window then mean by valid count
            compressed_steps_inputs_embeds = padded_steps_inputs_embeds.reshape(bsz, compressed_steps_length, r, -1).sum(dim=2)
            compressed_steps_attention_mask = padded_steps_attention_mask.reshape(bsz, compressed_steps_length, r).sum(dim=2)
            valid_counts = compressed_steps_attention_mask.to(data_dtype)
            if bool(getattr(self.finetuning_args, "colar_sqrt_mean", False)):
                valid_counts = valid_counts.sqrt()
            compressed_steps_inputs_embeds = compressed_steps_inputs_embeds / (valid_counts.unsqueeze(-1) + 1e-5)
            compressed_steps_attention_mask = (compressed_steps_attention_mask != 0).long()

            # labels: sample one token index per window using original input ids
            compressed_steps_labels_full = padded_steps_input_ids.reshape(bsz, compressed_steps_length, r)
            rand_idx = self._sample_indices_from_mask_3d(
                padded_steps_attention_mask.reshape(bsz, compressed_steps_length, r)
            )
            compressed_steps_labels = torch.gather(compressed_steps_labels_full, dim=2, index=rand_idx).squeeze(dim=2)

            # Build embeds/labels with compression
            q_emb = self.embeddings(q_ids)
            a_emb = self.embeddings(a_ids)
            s_emb = compressed_steps_inputs_embeds
            s_mask = compressed_steps_attention_mask
            s_len = compressed_steps_length

            inputs_embeds = torch.cat([q_emb, s_emb, a_emb], dim=1)
            attn_mask = torch.cat([q_mask, s_mask, a_mask], dim=1)
            position_ids = self._get_position_ids(attn_mask)

            labels = torch.cat([q_ids, compressed_steps_labels, a_ids], dim=1).clone()
            labels[labels == tokenizer.pad_token_id] = -100
            labels[:, :q_len] = -100  # mask question tokens

        # Main forward (embeddings path)
        outputs = model(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            position_ids=position_ids,
            labels=labels,
            output_hidden_states=True,
            **mm_kwargs,
        )
        ce_loss = outputs.loss

        # Latent embedding modeling on steps tokens (predict next token embedding)
        last_hidden = outputs.hidden_states[-1]
        s_hidden = last_hidden[:, q_len : q_len + s_len, :]

        # gold embeds: next-token embeddings for step tokens, built from inputs_embeds (shift by 1)
        with torch.no_grad():
            gold_embeds = inputs_embeds[:, q_len + 1 : q_len + s_len + 1, :]
        emb_std = float(getattr(self.finetuning_args, "colar_embeds_std", 1.0))

        # Align lengths (when suffix/prefix introduces off-by-one)
        min_len = min(s_hidden.size(1), gold_embeds.size(1))
        if min_len == 0:
            total_loss = ce_loss
            return (total_loss, outputs) if return_outputs else total_loss

        s_hidden = s_hidden[:, :min_len, :]
        gold_embeds = gold_embeds[:, :min_len, :]
        s_mask_eff = s_mask[:, :min_len]

        dist = self.latent_policy(s_hidden)  # Normal(mean, std)
        if self.finetuning_args.colar_embed_modeling_loss == "nll":
            embed_loss_map = -dist.log_prob(gold_embeds.detach() / emb_std).mean(dim=-1)
        else:  # "mse"
            pred_embeds = dist.rsample()
            embed_loss_map = F.mse_loss(pred_embeds, gold_embeds.detach() / emb_std, reduction="none").mean(dim=-1)

        embed_loss = (embed_loss_map * s_mask_eff).sum() / (s_mask_eff.sum() + 1e-6)

        # Entropy regularization (only meaningful for stochastic policy)
        entropy = dist.entropy().mean(dim=-1)
        entropy = (entropy * s_mask_eff).sum() / (s_mask_eff.sum() + 1e-6)

        total_loss = self.finetuning_args.colar_ce_weight * ce_loss
        total_loss = total_loss + self.finetuning_args.colar_embed_modeling_weight * embed_loss
        total_loss = total_loss + self.finetuning_args.colar_entropy_weight * entropy

        # Optional predicted-embedding forward (useful when loss is NLL)
        if (
            self.finetuning_args.colar_pred_embed_forward_weight > 1e-8
            and self.finetuning_args.colar_embed_modeling_loss == "nll"
        ):
            with torch.no_grad():
                pred_embeds = dist.rsample() * emb_std  # restore scale
            # build s_emb_pred aligned to current steps embedding shape (compressed or not)
            if r == 1:
                s_emb_pred = self.embeddings(s_ids).clone()
            else:
                s_emb_pred = s_emb.clone()
            # replace from index 1 to align "next token" targets
            repl_len = min(s_emb_pred.size(1) - 1, pred_embeds.size(1))
            if repl_len > 0:
                s_emb_pred[:, 1 : 1 + repl_len, :] = pred_embeds[:, :repl_len, :]
                inputs_embeds_pred = torch.cat([q_emb, s_emb_pred, a_emb], dim=1)
                outputs_pred = model(
                    inputs_embeds=inputs_embeds_pred,
                    attention_mask=attn_mask,
                    position_ids=position_ids,
                    labels=labels,
                    output_hidden_states=False,
                )
                total_loss = total_loss + self.finetuning_args.colar_pred_embed_forward_weight * outputs_pred.loss

        # Adjust loss scaling if HF passes num_items_in_batch
        num_items_in_batch = kwargs.get("num_items_in_batch", bsz)
        if num_items_in_batch and num_items_in_batch > 0 and num_items_in_batch != bsz:
            scale = bsz / float(num_items_in_batch)
            total_loss = total_loss * scale

        return (total_loss, outputs) if return_outputs else total_loss


