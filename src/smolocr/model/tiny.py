"""Offline random-weight fixtures. Never fetch tokenizer or model assets."""

from dataclasses import replace

from PIL import Image

from smolocr.preprocessing import Policy
from smolocr.preprocessing.images import prepare_image
from smolocr.preprocessing.sequence import IMAGE_ID, MARKERS, Assembler


class StandIn:
    chat_template = None
    bos_token_id = eos_token_id = pad_token_id = unk_token_id = 0
    all_special_ids = [0]
    ids = {m: i for i, m in enumerate(MARKERS.values(), IMAGE_ID)}

    def __len__(self):
        return 49218

    def decode(self, ids, **kwargs):
        return "".join(chr(i) if i < 128 else "�" for i in ids if i)

    def encode(self, text, **kwargs):
        return [self.ids[text]] if text in self.ids else list(text.encode())


def fixture(split=False, color="red", policy=None):
    image = Image.new("RGB", (1024 if split else 512, 512), color)
    if split:
        image.paste("blue", (512, 0, 1024, 512))
    return prepare_image(image, "text", policy or Policy.load())


def build(dtype, side="right", seed=11):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, Siglip2VisionConfig, Siglip2VisionModel

    from smolocr.model.connection import Connection

    torch.manual_seed(7)
    vision = Siglip2VisionModel(
        Siglip2VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            patch_size=16,
            num_patches=1024,
        )
    )
    lm = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=IMAGE_ID,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=4096,
            tie_word_embeddings=True,
            bos_token_id=0,
            eos_token_id=0,
        )
    ).to(dtype)
    assembler = Assembler(StandIn(), replace(Policy.load(), padding_side=side))
    return Connection(vision, lm, assembler, backbone_seed=7, tag_seed=seed).eval()
