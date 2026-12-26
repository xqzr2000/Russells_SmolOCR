"""Fictional CPU checks. Also runnable via unittest without pytest or cached assets."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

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

    def encode(self, text, **kwargs):
        return [self.ids[text]] if text in self.ids else list(text.encode())


def fixture(split=False, color="red", policy=None):
    image = Image.new("RGB", (1024 if split else 512, 512), color)
    if split:
        image.paste("blue", (512, 0, 1024, 512))
    return prepare_image(image, "text", policy or Policy.load())


class PromptTests(unittest.TestCase):
    def test_inputs(self):
        policy = Policy.load()
        assembler = Assembler(StandIn(), policy)
        assert (policy.model["vision_hidden"], policy.model["lm_hidden"]) == (1152, 2048)
        assert policy.per_tile == (512 // 16 // 2) ** 2 == 256
        for split, tags in [(False, [49153]), (True, [49153, 49154, 49155])]:
            ids = assembler.prompt(fixture(split))
            assert ids[0] == 0 and ids[-5:] == tuple(b"OCR:\n")
            assert len(ids) == 6 + 257 * len(tags)
            for i, tag in enumerate(tags):
                assert ids[1 + 257*i:1 + 257*(i+1)] == (tag,) + (IMAGE_ID,) * 256

    def test_reachable_tags(self):
        from smolocr.model.tokens import image_layout

        observed = set()
        for rows in range(1, 5):
            for cols in range(1, 5):
                if rows * cols <= 4:
                    tags = image_layout(cols * 512, rows * 512)[::2]
                    observed.update(StandIn.ids[tag] for tag, _ in tags)
                    assert len(tags) <= 5
        assert observed == {49153, 49154, 49155, 49156, 49157, 49162, 49163, 49170, 49178}

    def test_targets(self):
        image = fixture()
        assembler = Assembler(StandIn(), Policy.load())
        for target in ["", *MARKERS.values()]:
            assert assembler.assemble(image, target).audit["reason"]
        n = 4096 - len(assembler.prompt(image)) - 1
        assert assembler.assemble(image, "x"*n).audit["reason"] is None
        assert assembler.assemble(image, "x"*(n+1)).audit["reason"] == "context_overflow"

    def test_inventory(self):
        manifest = json.loads(Path("configs/phase1b-weights.json").read_text())
        pins = json.loads(Path("configs/phase1b-candidates.json").read_text())
        for key, item in zip(["tokenizer", "vision"], manifest["models"], strict=True):
            for field in ["repository", "revision"]:
                assert item[field] == pins[key][field]
            self.assertRegex(item["expected_sha256"], "^[0-9a-f]{64}$")
        assert sum(i["expected_bytes"] for i in manifest["models"]) == manifest["expected_bytes"]


def build(dtype, side="right", seed=11):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, Siglip2VisionConfig, Siglip2VisionModel

    from smolocr.model.connection import Connection

    torch.manual_seed(7)
    vision = Siglip2VisionModel(Siglip2VisionConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        patch_size=16, num_patches=1024,
    ))
    lm = LlamaForCausalLM(LlamaConfig(
        vocab_size=IMAGE_ID, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
        tie_word_embeddings=True, bos_token_id=0, eos_token_id=0,
    )).to(dtype)
    assembler = Assembler(StandIn(), replace(Policy.load(), padding_side=side))
    return Connection(vision, lm, assembler, backbone_seed=7, tag_seed=seed).eval()


class ConnectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            import transformers
        except ModuleNotFoundError as error:
            raise unittest.SkipTest(str(error)) from error
        print(torch.__version__, transformers.__version__)
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def test_boundaries(self):
        import torch

        model = build(torch.float32)
        for size in (15, 25):
            with self.assertRaises(ValueError):
                model.adapter(torch.zeros(1, size, 16))

    def test_initialization(self):
        import torch
        from torch.nn.functional import normalize

        model = build(torch.float32)
        rows = model.tags.weight.detach()
        assert torch.equal(rows, build(torch.float32).tags.weight)
        assert not torch.equal(rows, build(torch.float32, seed=12).tags.weight)
        cosine = (normalize(rows) @ normalize(rows).T - torch.eye(65)).abs().max()
        base = model.lm.get_input_embeddings().weight
        ratio = rows.square().mean().sqrt() / base.square().mean().sqrt()
        print("max absolute cosine, RMS ratio", cosine.item(), ratio.item())
        assert cosine < 0.9 and 0.9 < ratio < 1.1

    def test_steps(self):
        import torch

        for dtype in (torch.float32, torch.bfloat16):
            model = build(dtype)
            frozen = {k:v.clone() for k,v in model.state_dict().items()
                      if k.startswith(("vision.", "lm."))}
            optimizer = model.optimizer()
            group, = optimizer.param_groups
            assert group["weight_decay"] == group["momentum"] == 0
            assert set(group["params"]) == {*model.adapter.parameters(), model.tags.weight}
            for split in (True, False):
                image = fixture(split)
                optimizer.zero_grad(set_to_none=True)
                before = model.tags.weight.detach().clone()
                adapter = model.adapter.norm.weight.detach().clone()
                loss, scores = model([image], ["hi"])
                assert torch.isfinite(loss) and scores.dtype == loss.dtype == torch.float32
                assert scores.shape == (3, IMAGE_ID)
                loss.backward()
                norms = {k:p.grad.norm().item() for k,p in model.adapter.named_parameters()}
                assert all(0 < v < float("inf") for v in norms.values())
                grad = model.tags.weight.grad.norm(dim=1)
                count = 3 if split else 1
                assert torch.isfinite(grad).all() and (grad[:count] > 0).all()
                assert not grad[count:].any()
                optimizer.step()
                print(dtype, split, loss.item(), norms, grad[:count].tolist())
                assert not torch.equal(adapter, model.adapter.norm.weight)
                assert (before != model.tags.weight).any(1).tolist() == [i<count for i in range(65)]
                originals = [*model.vision.parameters(), *model.lm.parameters()]
                assert all(p.grad is None for p in originals)
                state = model.state_dict()
                assert all(torch.equal(v, state[k]) for k,v in frozen.items())
                assert model.lm.lm_head.weight is model.lm.get_input_embeddings().weight
            with TemporaryDirectory() as folder:
                path = Path(folder)/"adapter.pt"
                model.save(path)
                state = torch.load(path, weights_only=True)
                assert set(state) == {"metadata", "tags", "adapter"}
                fresh = build(dtype)
                fresh.restore(path)
                for image in [fixture(), fixture(True)]:
                    assert torch.equal(model.next_scores(image), fresh.next_scores(image))
                for key in ("vision", "markers", "backbone_seed", "policy"):
                    torch.save({**state,"metadata":{**state["metadata"],key:None}},path)
                    with self.assertRaises(ValueError):
                        fresh.restore(path)

    def test_causal_scores(self):
        import torch
        from torch.nn import functional as F

        for side in ("left", "right"):
            model = build(torch.float32, side)
            single, split = fixture(policy=model.policy), fixture(True, policy=model.policy)
            shapes = []
            model.lm.lm_head.register_forward_pre_hook(
                lambda _, args, log=shapes: log.append(tuple(args[0].shape))
            )
            loss, scores = model([single, split], ["ab", "c"])
            assert shapes == [(5, 32)]
            expected = F.cross_entropy(scores, torch.tensor([97, 98, 0, 99, 0]))
            torch.testing.assert_close(loss, expected)
            for image, offset in ((single, 0), (split, 3)):
                prompt = model.next_scores(image)
                assert shapes[-1] == (1, 32)
                torch.testing.assert_close(prompt[0], scores[offset], atol=1e-5, rtol=1e-4)
                assert 0 <= model.generate_one(image) < IMAGE_ID
            with self.assertRaises(ValueError):
                model.next_scores(replace(split, pixels=split.pixels[:1]))

    def test_sensitivity(self):
        import torch

        model = build(torch.float32)
        split = fixture(True)
        swapped = replace(split, pixels=split.pixels[[0, 2, 1]])
        assert model.assembler.prompt(split) == model.assembler.prompt(swapped)
        for a, b in [(fixture(), fixture(color="green")), (split, swapped)]:
            scores = model.next_scores(a)
            assert torch.equal(scores, model.next_scores(a))
            delta = (scores-model.next_scores(b)).abs().max().item()
            print("max score change", delta)
            assert delta > 1e-6
