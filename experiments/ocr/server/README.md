# Fine-tuning the block recogniser

LoRA fine-tuning of `Qwen/Qwen3-VL-8B-Instruct` (Apache-2.0) on the text blocks of the benchmark.

## Data

```bash
python experiments/ocr/server/build_package.py
```

writes a self-contained folder `work/ocr_ft/package/` and its archive for a GPU server:

| Path | What |
|---|---|
| `data/train.jsonl` | 8,636 blocks of the 70 public training pages |
| `data/valid.jsonl` | 979 blocks of the 8 validation pages |
| `data/test.jsonl` | 1,812 blocks of the 15 test pages |
| `images/` | page scans; the blocks are cropped on the fly as in the pipeline |

Each row: `image`, `box` (x1, y1, x2, y2, page-normalised), `text` (reference, one line), `page`, `block`, `type`, `public`.
The released model was trained on 87 pages (10,565 blocks): these 70 and 17 pages that cannot be released.

## Training and inference

Run inside the package folder:

```bash
pip install -r requirements.txt
python train_lora.py --out runs/ft_x1.5 --scale 1.5 --grad-checkpoint
python infer.py --adapter runs/ft_x1.5/best --name qwen3-vl-8b-ft-x1.5 --scale 1.5 --split valid
python infer.py --no-adapter --name qwen3-vl-8b-fp-x1.5 --scale 1.5 --split valid     # without fine-tuning
```

`--scale` (enlargement of the crop) must be the same in training and inference. An interrupted training is continued with
`--resume`. The base model is loaded in bf16 (17.5 GB); `--grad-checkpoint`, `--max-pixels` and `--load-4bit` reduce memory.

To score the predictions, copy `pred/<name>` to `work/ocr/<name>` and run
`python experiments/ocr/ocr_bench.py score --splits val --models <name>`.

## Merging the adapter

```bash
python merge_lora.py --adapter runs/ft_x1.5/best --out merged/qwen3-vl-8b-ft-x1.5 --check 20
mlx_vlm.convert --hf-path merged/qwen3-vl-8b-ft-x1.5 --mlx-path qwen3-vl-8b-ft-x1.5-4bit -q --q-bits 4     # Apple Silicon
```

The merged model (bf16, about 17.5 GB) loads without peft. `--check 20` compares it with base + adapter on 20 validation blocks.
