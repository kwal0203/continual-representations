import re

import torch

from ..contracts import Capabilities
from .base import Batch, CaptureSpec, Trainable


class Smol(Trainable):
    def __init__(self, root, c):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        super().__init__()
        self.device = c["device"]
        m = c["model"]
        name = m.get("local_path", m["name"])
        kw = dict(revision=m["revision"], local_files_only="local_path" in m)
        self.proc = AutoProcessor.from_pretrained(name, use_fast=False, **kw)
        self.proc.image_processor.size = {"longest_edge": 512}
        self.proc.tokenizer.padding_side = "right"
        self.dtype = getattr(torch, m["precision"])
        base = AutoModelForImageTextToText.from_pretrained(name, dtype=self.dtype, **kw)
        targets = [
            k
            for k, _ in base.named_modules()
            if ".text_model.layers." in k and k.endswith((".q_proj", ".v_proj"))
        ]
        if len(targets) != 2 * len(base.model.text_model.layers):
            raise ValueError("language projections unavailable")
        self.net = get_peft_model(
            base, LoraConfig(r=m["rank"], lora_alpha=m["alpha"], target_modules=targets)
        )
        self.core.connector.requires_grad_(m["train_connector"])
        expected = sum(
            m["rank"] * (layer.in_features + layer.out_features)
            for name, layer in self.core.text_model.named_modules()
            if name.endswith((".q_proj", ".v_proj"))
        )
        actual = sum(
            p.numel() for k, p in self.named_parameters() if "lora_" in k and p.requires_grad
        )
        if actual != expected:
            raise ValueError(f"expected {expected} trainable LoRA parameters, found {actual}")
        self.to(self.device)
        if any(p.requires_grad for p in self.core.vision_model.parameters()) or not any(
            "lora_" in k and p.requires_grad for k, p in self.named_parameters()
        ):
            raise ValueError("invalid freeze policy")

    @property
    def core(self):
        return self.net.get_base_model().model

    def capture_root(self):
        return self.core

    def capture_sites(self):
        core = self.core
        w = core.config.text_config.hidden_size
        return {
            "vision": CaptureSpec(
                core.vision_model,
                core.config.vision_config.hidden_size,
                "post vision norm",
                tiled=True,
            ),
            "projector": CaptureSpec(core.connector, w, "connector output", tiled=True),
            **{
                f"decoder.{i}": CaptureSpec(b, w, "post residual before final norm")
                for i, b in enumerate(core.text_model.layers)
            },
        }

    def prepare(self, examples, answers=None):
        images, qs = zip(*[(p.image, p.text) for p in examples])
        prompts = [
            self.proc.apply_chat_template(
                [dict(role="user", content=[dict(type="image"), dict(type="text", text=q)])],
                add_generation_prompt=True,
                tokenize=False,
            )
            for q in qs
        ]

        def encode(text):
            return self.proc(text=text, images=list(images), padding=True, return_tensors="pt").to(
                self.device
            )

        x = encode(prompts)
        x["pixel_values"] = x.pixel_values.to(self.dtype)
        ids = x.input_ids
        valid = x.attention_mask.bool()
        visual = ids == self.core.config.image_token_id
        special = torch.isin(
            ids, torch.tensor(self.proc.tokenizer.all_special_ids, device=self.device)
        )
        tiles = x.pixel_values.ne(0).flatten(2).any(2)
        patch = self.core.config.vision_config.patch_size
        pm = (
            x.pixel_attention_mask.unfold(2, patch, patch)
            .unfold(3, patch, patch)
            .bool()
            .any((-2, -1))
        )
        scale = self.core.config.scale_factor
        projected = pm.unfold(2, scale, scale).unfold(3, scale, scale).any((-2, -1))

        def flatten(mask):
            return torch.nn.utils.rnn.pad_sequence(
                [v[t].flatten() for v, t in zip(mask, tiles)], batch_first=True
            )

        masks = dict(
            tiles=tiles.sum(1).tolist(),
            vision=flatten(pm),
            projector=flatten(projected),
            visual_mean=visual,
            text_mean=valid & ~special & ~visual,
            last=valid,
            attention_mask=valid,
        )
        if not torch.equal(visual.sum(1), tiles.sum(1) * projected.size(2) * projected.size(3)):
            raise ValueError("image placeholders mismatch")
        batch = Batch(dict(x), masks)
        if answers is not None:
            full = encode([p + " " + a + "<end_of_utterance>\n" for p, a in zip(prompts, answers)])
            batch = self.append(batch, answers)
            for row, mask, actual in zip(
                batch.inputs["input_ids"], batch.inputs["attention_mask"], full.input_ids
            ):
                n = int(mask.sum())
                if not torch.equal(row[:n], actual[:n]) or actual[
                    n
                ] != self.proc.tokenizer.convert_tokens_to_ids("<end_of_utterance>"):
                    raise ValueError("chat answer boundary mismatch")
        return batch

    def append(self, batch, answers):
        tok = self.proc.tokenizer
        rows = []
        labels = []
        for ids, mask, a in zip(batch.inputs["input_ids"], batch.inputs["attention_mask"], answers):
            prefix = ids[mask.bool()]
            tokens = tok.encode(" " + a, add_special_tokens=False)
            if not tokens or set(tokens) & set(tok.all_special_ids):
                raise ValueError("invalid answer")
            suffix = ids.new_tensor(tokens)
            rows.append(torch.cat([prefix, suffix]))
            labels.append(torch.cat([torch.full_like(prefix, -100), suffix]))
        pad = torch.nn.utils.rnn.pad_sequence
        ids = pad(rows, batch_first=True, padding_value=tok.pad_token_id)
        mask = (
            torch.arange(ids.size(1), device=self.device)[None, :]
            < ids.new_tensor(list(map(len, rows)))[:, None]
        )
        return Batch(
            dict(batch.inputs, input_ids=ids, attention_mask=mask.long()),
            {},
            pad(labels, batch_first=True, padding_value=-100),
        )

    def forward_prompt(self, batch):
        output = self.core(**batch.inputs, use_cache=False)
        batch.projected = output.image_hidden_states.detach()
        return output

    def logp(self, b):
        logits = self.net(**b.inputs, use_cache=False).logits[:, :-1]
        y = b.labels[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            logits.float().transpose(1, 2), y, reduction="none"
        )
        return -loss.sum(1) / (y != -100).sum(1)

    def training_loss(self, batch):
        return -self.logp(batch).mean()

    def score_candidates(self, batch, task):
        if getattr(batch, "projected", None) is not None:
            inputs = {k: v for k, v in batch.inputs.items() if not k.startswith("pixel_")}
            batch = Batch(dict(inputs, image_hidden_states=batch.projected), {})
        return torch.stack(
            [
                self.logp(self.append(batch, [a] * len(batch.inputs["input_ids"])))
                for a in task.candidates
            ],
            1,
        )


def configure(m):
    if (
        set(m)
        - set("adapter name revision precision rank alpha train_connector local_path".split())
        or not m.get("name")
        or not re.fullmatch("[a-f0-9]{40}", m.get("revision", ""))
        or m["precision"] not in ("float32", "bfloat16")
        or min(m["rank"], m["alpha"]) <= 0
        or type(m["train_connector"]) is not bool
    ):
        raise ValueError("invalid SmolVLM config or unpinned revision")
    return Capabilities(
        ("image", "text"),
        "mean_answer_log_probability",
        "lora",
        {
            "vision": ("mean",),
            "projector": ("mean",),
            "decoder.*": ("visual_mean", "text_mean", "last"),
        },
    )
