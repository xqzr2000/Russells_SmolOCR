"""CPU connection for a SigLIP2 vision model and a tied Llama causal LM."""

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
        scale = weight.norm(dtype=torch.float32) / weight.numel() ** 0.5
        rows = torch.randn(len(MARKERS) - 1, width, generator=rng) * scale
        self.tags = nn.Embedding.from_pretrained(rows, freeze=False)
        self.metadata = dict(
            version=1, policy=self.policy.fingerprint, markers=dict(assembler.markers),
            vision=vision.config.to_json_string(), decoder=lm.config.to_json_string(),
            backbone_seed=backbone_seed, tag_seed=tag_seed, dtype=str(weight.dtype),
            init="cpu-normal-base-rms", eps=self.adapter.norm.eps,
        )

    def optimizer(self, lr=0.01):
        # No decay and no momentum, including on rows used in an earlier batch.
        return torch.optim.SGD([*self.adapter.parameters(), self.tags.weight], lr=lr)

    def project(self, pixels):
        # SigLIP2 expects flattened HWC patches in raster order, even for fixed tiles.
        x = torch.as_tensor(pixels)
        n = len(x)
        if not 1 <= n <= 5 or x.shape[1:] != (3, 512, 512):
            raise ValueError("expected one to five 512px RGB tiles")
        patches = x.reshape(n, 3, 32, 16, 32, 16).permute(0, 2, 4, 3, 5, 1)
        features = self.vision(
            pixel_values=patches.reshape(n, 1024, 768).to(self.vision.dtype),
            pixel_attention_mask=torch.ones(n, 1024, dtype=torch.long),
            spatial_shapes=torch.full((n, 2), 32, dtype=torch.long),
        ).last_hidden_state
        if features.shape != (n, 1024, self.vision.config.hidden_size):
            raise ValueError("missing spatial grid")
        return self.adapter(features.float())

    def hidden(self, batch, pixels):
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
            inputs_embeds=inputs, attention_mask=mask,
            position_ids=(mask.cumsum(1) - 1).clamp_min(0), use_cache=False,
        ).last_hidden_state

    def forward(self, images, answers):
        examples = [self.assembler.assemble(i, a) for i, a in zip(images, answers, strict=True)]
        batch = collate(examples, self.policy)
        active = prediction_mask(batch)
        hidden = self.hidden(batch, [i.pixels for i in images])
        scores = self.lm.get_output_embeddings()(hidden[:, :-1][active]).float()
        return F.cross_entropy(scores, batch.labels[:, 1:][active]), scores

    @torch.no_grad()
    def next_scores(self, image):
        """One greedy decoding step at most. ID zero ends the sequence."""
        ids = torch.tensor([self.assembler.prompt(image)])
        batch = Batch(ids, None, torch.ones_like(ids))
        last = self.hidden(batch, [image.pixels])[:, -1]
        return self.lm.get_output_embeddings()(last).float()

    def generate_one(self, image):
        return int(self.next_scores(image).argmax(-1).item())

    def save(self, path):
        torch.save(dict(metadata=self.metadata, adapter=self.adapter.state_dict(),
                        tags=self.tags.state_dict()), path)

    def restore(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["metadata"] != self.metadata:
            raise ValueError("incompatible integration metadata")
        self.adapter.load_state_dict(state["adapter"])
        self.tags.load_state_dict(state["tags"])
