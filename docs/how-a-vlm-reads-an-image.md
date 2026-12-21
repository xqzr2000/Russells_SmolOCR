# How a VLM reads an image

Study notes for one of SmolOCR's learning goals: **understand, at the level of tensor shapes, how an image becomes something a language model can reason over.** Every number here is SmolOCR's own setting from [configs/model.yaml](../configs/model.yaml), and every claim about the code points to the line that does it.

## The question I started with

I assumed a vision-language model worked in two steps: a vision model describes the image in detailed text, and then the language model reasons over that text. That is wrong for the models I'm building on. The language model reasons over the image directly, so I wanted to know how.

For a text-only LLM I know the path: text → tokenizer → token IDs → embedding lookup → position information → transformer layers → logits → pick a token → back to text. Three questions followed:

1. How does an image turn into tokens?
2. What happens to position embedding?
3. Is it two pipelines (image → text tokens, then text tokens → inference), or one?

Short answers:

1. **An image never becomes token IDs.** It is cut into patches, and each patch becomes a vector. A small network (the connector) reshapes those vectors to the LLM's embedding width, and they go into the LLM's input sequence in place of reserved placeholder tokens. They skip the embedding lookup, because they already are embeddings.
2. **Position is handled twice.** The vision encoder adds a learned 2D-grid position to each patch. The LLM then gives the image vectors ordinary 1D positions, 0, 1, 2, …, exactly like text. In SmolOCR the LLM gets no explicit 2D coordinates.
3. **One pipeline, one forward pass, and no text in the middle.** The vision encoder and the LLM are two stacks of layers joined by the connector. The training loss on the output text flows back through all of them.

## Side by side

| Step | Text, in SmolLM2-1.7B | Image, in SmolOCR |
| --- | --- | --- |
| Raw input | a string | a crop's pixels, split into 512×512 tiles |
| Split into units | BPE cuts text into pieces | cut each tile into 16×16-pixel patches: 32×32 = **1,024 patches** |
| Units to vectors | look up each token ID in a 49,152 × 2,048 table | a linear map from each patch's 16·16·3 = 768 pixel values to a 1,152-wide vector (a 16×16 convolution with stride 16 does exactly this, in [nanoVLM](https://github.com/huggingface/nanoVLM/blob/main/models/vision_transformer.py)) |
| Position | RoPE, applied inside every attention layer | a learned vector per grid slot, **added** to each patch vector once, before the first layer |
| Contextualize | 24 causal transformer layers | SigLIP2's 27 transformer layers, with **bidirectional** attention: every patch sees every other patch |
| Shrink and translate | – | the connector: merge each 2×2 block of patches (4 × 1,152 = 4,608 wide), then a 2-layer MLP to 2,048 wide: **256 vectors per tile** ([connector.py](../src/smolocr/model/connector.py)) |
| Join | – | the 256 vectors replace 256 `<\|image\|>` placeholders in the LLM's input |
| Reason and write | the same 24 layers read image vectors and text together, then the LM head picks the next **text** token | same |

The last row matters: the output side never changes. The LM head still scores the 49,152 text tokens, and the model only ever writes text. Images are an input-only modality here.

## 1. "Image to token" means image to vector

A text token is an integer that indexes a row of the embedding table, and the row is the vector the model actually computes with. The integer is only a way of naming one of 49,152 fixed vectors.

An image patch skips the naming step. Its vector is computed from its pixels, so it can take any value, not one of a fixed list. That is why people say *visual tokens* or *soft tokens*: they occupy token slots in the sequence, but no vocabulary entry stands for them.

To give them slots, the prompt is built with placeholder tokens, and nanoVLM overwrites their embeddings ([`_replace_img_tokens_with_embd`](https://github.com/huggingface/nanoVLM/blob/main/models/vision_language_model.py)):

```python
token_embd = self.decoder.token_embedding(input_ids)          # look up text tokens, placeholders included
image_embd = self.MP(self.vision_encoder(images_tensor))      # pixels -> patches -> SigLIP2 -> connector
mask = (input_ids == self.tokenizer.image_token_id)
token_embd[mask] = image_embd.view(-1, image_embd.size(-1))   # placeholders now hold image vectors
logits, _ = self.decoder(token_embd, ...)                     # one LLM pass over the mixed sequence
```

From the LLM's first layer onward, an image vector and a word vector are the same kind of object: a 2,048-wide row in the sequence.

### Why the connector has to be trained

SigLIP2's output vectors live in SigLIP2's own space; it was trained to match images with captions, not to speak SmolLM2's language. A random 2,048-wide vector means nothing to SmolLM2. **Stage 1 trains only the connector** ([`freeze_for_stage1`](../src/smolocr/model/connector.py)), so that its outputs land where SmolLM2's layers can make use of them. Stage 2 then unfreezes everything, so the encoder and the LLM can adapt to each other too.

## 2. Position, twice

### Inside the vision encoder: a learned 2D grid

The 1,024 patches are flattened row by row into a list, and a learned position vector is added to each, one per grid slot ([nanoVLM `ViTPatchEmbeddings`](https://github.com/huggingface/nanoVLM/blob/main/models/vision_transformer.py)):

```python
x = self.conv(x).flatten(2).transpose(1, 2)   # (batch, 1024, 1152): one vector per patch
x = x + self.position_embedding               # (1, 1024, 1152): learned, one per slot
```

The list is 1D, but the encoder learned in pretraining which slots sit next to each other on the grid, above or beside. After 27 layers of bidirectional attention, each patch vector carries what it shows and where it sits relative to the rest of the tile.

The 2×2 merge keeps locality: it concatenates four *neighbouring* patches, so each of the 256 output vectors covers one 32×32-pixel square of the tile.

### Inside the LLM: plain 1D positions

The LLM numbers its whole input 0, 1, 2, … and applies RoPE, as it does for text. Image vectors get consecutive positions in row-major order, just as if they were words in a sentence. nanoVLM does nothing special for them.

So how does SmolOCR's LLM know that vector 17 is under vector 1, and not just after vector 16? Three ways, none of them explicit coordinates:

1. **The vectors already contain it.** SigLIP2 mixed spatial context into every vector before the LLM saw them.
2. **Tile tags.** Between tiles, nanoVLM inserts ordinary text tokens such as `<row_1_col_2>` ([`get_image_string`](https://github.com/huggingface/nanoVLM/blob/main/data/processors.py)). They are the LLM's only explicit sign of a tile's place on the page.
3. **A fixed pattern.** Every tile is 256 vectors, 16 per row, always. The LLM can learn that a step of 16 positions means one row down.

### Other designs, including the baseline

Giving the LLM explicit 2D positions is a design choice, and the model I'm comparing against makes it differently:

- **Qwen2-VL** introduced M-RoPE ([paper](https://arxiv.org/abs/2409.12191)): each visual token gets separate time, height and width position IDs, so the LLM's attention sees the grid directly.
- **PaddleOCR-VL** uses 3D-RoPE in its language model and a NaViT-style encoder that reads images at native resolution instead of fixed 512-pixel tiles ([paper](https://arxiv.org/abs/2510.14528)).

SmolOCR keeps nanoVLM's plain 1D positions. Whether that costs anything shows up where layout matters most, in tables, and that is one thing the results can be read for.

## 3. One pipeline, not two

There is no text between the encoder and the LLM. Generating one answer goes like this:

1. **Prefill, once.** The image goes through SigLIP2 and the connector, the vectors are put in the placeholder slots, and the LLM processes the whole sequence (image vectors, then the `OCR:` prompt) in one pass, saving each layer's keys and values (the KV cache).
2. **Decode, one token at a time.** Each new text token attends to everything before it, all the image vectors included, through the cache. The image is never re-encoded or summarized: every step can look back at every visual vector.

In training, the loss is cross-entropy on the answer tokens only (nanoVLM sets the other targets to -100), and its gradient flows from the LLM back through the connector, and in Stage 2 into SigLIP2. That end-to-end gradient is what makes it one model.

### Why "describe, then reason" would fail at OCR

The two-step design exists (a captioner feeding an LLM), but its weak point is the caption. Whatever the caption leaves out, the LLM can never get back. For OCR, a caption like "a table with three columns of prices" throws away the very thing the task needs, every character in every cell. Writing a caption good enough to keep all of it *is* OCR, so the hard part would just move into the captioner. Passing hundreds of vectors instead keeps the detail and lets training decide what the LLM pulls out of them.

## 4. Worked example: one 1024×512 crop

[`image_layout`](../src/smolocr/model/tokens.py) mirrors nanoVLM's order. For a 1024×512 crop (two tiles side by side):

| Positions | Tokens | Count |
| --- | --- | ---: |
| 0 | `<\|global_image\|>` (text tag) | 1 |
| 1–256 | the whole crop shrunk to one 512 tile: image vectors | 256 |
| 257 | `<row_1_col_1>` (text tag) | 1 |
| 258–513 | left tile: image vectors | 256 |
| 514 | `<row_1_col_2>` (text tag) | 1 |
| 515–770 | right tile: image vectors | 256 |
| 771… | `OCR:` prompt, then the answer the model writes | |

That is 768 image vectors and 3 tags before the prompt, all in one 1D sequence that has to fit in SmolLM2's 4,096 positions ([`sequence_length`](../src/smolocr/model/tokens.py)).

Two things follow:

- **Images are expensive in tokens.** nanoVLM first resizes an image so each side is a multiple of 512, with the long side at most 2,048 pixels ([`DynamicResize`](https://github.com/huggingface/nanoVLM/blob/main/data/custom_transforms.py)). A square page at that limit is 16 tiles plus a global tile: 17 × 256 = 4,352 image vectors, more than the whole context. That is one reason SmolOCR reads cropped page elements rather than whole pages.
- **The 2×2 merge is a cost decision.** Without it, each tile would be 1,024 vectors, and this small crop alone would take 3,072 positions.

## Glossary: LLM terms and their VLM counterparts

| LLM | VLM image side |
| --- | --- |
| tokenizer | resize, tile, and cut into patches |
| token ID | none: patches never get IDs |
| embedding lookup | patch embedding (a linear map of pixels), then the encoder and connector |
| vocabulary size | none: visual vectors are continuous |
| position embedding (RoPE) | learned 2D grid positions in the encoder; ordinary 1D RoPE positions in SmolOCR's LLM |
| context length | shared: image vectors and text tokens both use up the 4,096 positions |
| LM head / next token | unchanged: the model only writes text |

## Checks to do with the real model

Cheap checks for when the Phase 2 smoke-test checkpoint exists. They are written down now so the predictions come before the results.

- **Shape check:** for one 1024×512 crop, confirm the placeholder count is 768 and the connector's output is (3, 256, 2048) before the splice.
- **Does the LLM use visual position?** Shuffle the 256 vectors within each tile at inference. If SigLIP2's baked-in position is enough, text should survive better than tables. *My prediction:*
- **Do the tile tags matter?** Replace `<row_i_col_j>` with one repeated tag and compare multi-tile crops. *My prediction:*
