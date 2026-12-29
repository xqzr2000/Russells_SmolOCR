"""Single-device connection for a SigLIP2 vision model and a tied Llama causal LM."""

import torch
from torch import nn
from torch.nn import functional as F

from smolocr.model.connector import MergeMLPConnector
from smolocr.preprocessing.loss import Batch, collate, insert_visual, prediction_mask
from smolocr.preprocessing.sequence import IMAGE_ID, MARKERS

FIRST_TAG = IMAGE_ID + 1


class Connection(nn.Module):
    def __init__(self, vision, lm, assembler, *, backbone_seed, tag_seed):
        super().__init__()
        self.assembler = assembler
        self.policy = assembler.policy
        self.vision = vision.requires_grad_(False).eval()
        self.lm = lm.requires_grad_(False).eval()
        weight = lm.get_input_embeddings().weight
        width = lm.config.hidden_size
        if weight.shape != (IMAGE_ID, width) or lm.get_output_embeddings().weight is not weight:
            raise ValueError("requires original tied base head")
        self.adapter = MergeMLPConnector(vision.config.hidden_size, width)
        rng = torch.Generator().manual_seed(tag_seed)
        scale = (weight.norm(dtype=torch.float32) / weight.numel() ** 0.5).cpu()
        rows = torch.randn(len(MARKERS) - 1, width, generator=rng) * scale
        self.tags = nn.Embedding.from_pretrained(rows, freeze=False)
        self.adapter.to(weight.device)
        self.tags.to(weight.device)
        self.metadata = dict(
            version=1,
            policy=self.policy.fingerprint,
            markers=dict(assembler.markers),
            vision=vision.config.to_json_string(),
            decoder=lm.config.to_json_string(),
            backbone_seed=backbone_seed,
            tag_seed=tag_seed,
            dtype=str(weight.dtype),
            init="cpu-normal-base-rms",
            eps=self.adapter.norm.eps,
        )

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()
        self.lm.eval()
        return self

    @property
    def device(self):
        return self.tags.weight.device

    def check_layout(self):
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("unsupported device")
        for module in (self.vision, self.lm, self.adapter, self.tags):
            frozen = module is self.vision or module is self.lm
            dtype = next(module.parameters()).dtype
            if dtype != torch.float32 and (
                not frozen or dtype not in (torch.bfloat16, torch.float16)
            ):
                raise ValueError("unsupported parameter dtype")
            for p in module.parameters():
                if p.device != self.device or p.dtype != dtype or p.requires_grad == frozen:
                    raise ValueError("inconsistent device, dtype or trainability")

    def optimizer(self, lr=0.01):
        # No decay and no momentum, including on rows used in an earlier batch.
        return torch.optim.SGD([*self.adapter.parameters(), self.tags.weight], lr=lr)

    def project(self, pixels):
        self.check_layout()
        x = torch.as_tensor(pixels, device=self.device)
        if x.dtype != torch.float32:
            raise ValueError("expected normalized fp32 pixels")
        n = len(x)
        if not 1 <= n <= 5 or x.shape[1:] != (3, 512, 512):
            raise ValueError("expected one to five 512px RGB tiles")
        # The pinned fixed-resolution SigLIP2 checkpoint uses SiglipVisionModel.
        kind = self.vision.config.model_type
        if kind == "siglip_vision_model":
            features = self.vision(pixel_values=x.to(self.vision.dtype)).last_hidden_state
        elif kind == "siglip2_vision_model":
            # NaFlex consumes flattened HWC patches in raster order.
            patches = x.reshape(n, 3, 32, 16, 32, 16).permute(0, 2, 4, 3, 5, 1)
            features = self.vision(
                pixel_values=patches.reshape(n, 1024, 768).to(self.vision.dtype),
                pixel_attention_mask=torch.ones(n, 1024, dtype=torch.long, device=self.device),
                spatial_shapes=torch.full((n, 2), 32, dtype=torch.long, device=self.device),
            ).last_hidden_state
        else:
            raise ValueError(f"unsupported vision model type: {kind}")
        if features.shape != (n, 1024, self.vision.config.hidden_size):
            raise ValueError("missing spatial grid")
        return self.adapter(features.float())

    def hidden(self, batch, pixels):
        self.check_layout()
        batch = batch.to(self.device)
        ids = batch.input_ids
        if ids.shape[1] > self.policy.model["max_seq_len"]:
            raise ValueError("context overflow")
        base = ids < IMAGE_ID
        tags = ids >= FIRST_TAG
        embedding = self.lm.get_input_embeddings()
        width = embedding.weight.shape[1]
        inputs = embedding.weight.new_zeros(*ids.shape, width)
        inputs[base] = embedding(ids[base])
        inputs[tags] = self.tags(ids[tags] - FIRST_TAG).to(inputs.dtype)
        vectors = [self.project(x) for x in pixels]
        inputs = insert_visual(batch, inputs, vectors, self.policy, width=width)
        mask = batch.attention_mask
        return self.lm.model(
            inputs_embeds=inputs,
            attention_mask=mask,
            position_ids=(mask.cumsum(1) - 1).clamp_min(0),
            use_cache=False,
        ).last_hidden_state

    def forward(self, images, answers):
        examples = [self.assembler.assemble(i, a) for i, a in zip(images, answers, strict=True)]
        batch = collate(examples, self.policy).to(self.device)
        active = prediction_mask(batch)
        hidden = self.hidden(batch, [i.pixels for i in images])
        scores = self.lm.get_output_embeddings()(hidden[:, :-1][active]).float()
        return F.cross_entropy(scores, batch.labels[:, 1:][active]), scores

    @torch.no_grad()
    def next_scores(self, image, generated=()):
        """One greedy decoding step at most. ID zero ends the sequence."""
        if any(not 0 <= i < IMAGE_ID or i in self.assembler.reserved for i in generated):
            raise ValueError("reserved generated prefix")
        ids = torch.tensor([(*self.assembler.prompt(image), *generated)], device=self.device)
        if ids.shape[1] >= self.policy.model["max_seq_len"]:
            raise ValueError("context overflow")
        batch = Batch(ids, None, torch.ones_like(ids))
        last = self.hidden(batch, [image.pixels])[:, -1]
        return self.lm.get_output_embeddings()(last).float()

    def generate_one(self, image):
        return int(self.next_scores(image).argmax(-1).item())

    def generate(self, image, *, max_new_tokens):
        """Count emitted EOS in ids and token_count, omit it from decoded text."""
        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError("positive decoding budget required")
        if len(self.assembler.prompt(image)) + max_new_tokens > self.policy.model["max_seq_len"]:
            raise ValueError("context overflow")
        tokenizer = self.assembler.tokenizer
        ids = []
        reason = "max_new_tokens"
        for _ in range(max_new_tokens):
            scores = self.next_scores(image, ids)
            if scores.shape != (1, IMAGE_ID) or not torch.isfinite(scores).all():
                raise ValueError("invalid base vocabulary scores")
            token = int(scores.argmax(-1).item())
            ids.append(token)
            if token == tokenizer.eos_token_id:
                reason = "eos"
                break
            if token in self.assembler.reserved:
                raise ValueError("reserved output")
        text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return dict(token_ids=ids, text=text, stop_reason=reason, token_count=len(ids))

    def save(self, path):
        torch.save(
            dict(
                metadata=self.metadata,
                adapter=self.adapter.state_dict(),
                tags=self.tags.state_dict(),
            ),
            path,
        )

    def restore(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["metadata"] != self.metadata:
            raise ValueError("incompatible integration metadata")
        self.adapter.load_state_dict(state["adapter"])
        self.tags.load_state_dict(state["tags"])
