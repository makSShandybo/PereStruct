# OCR fine-tuning on a GPU server

LoRA fine-tuning of `Qwen/Qwen3-VL-8B-Instruct` (Apache-2.0) on text blocks of the PereStruct benchmark.
The package is self-contained: page images, block boxes with gold text, training and inference scripts.

## Contents

| Path | What |
|---|---|
| `data/train.jsonl` | 10565 blocks of the 87 training pages (70 public + 17 unreleased, flag `public`) |
| `data/valid.jsonl` | 979 blocks of the 8 validation pages (model selection) |
| `data/test.jsonl` | 1812 blocks of the 15 test pages (read only by `infer.py --split test`) |
| `images/` | page scans; blocks are cropped on the fly exactly as the pipeline does |

Each row: `image`, `box` (x1, y1, x2, y2, page-normalised), `text` (gold, one line), `page`, `block`, `type`.

## Run

```bash
tar xf perestruct_ocr_ft.tar && cd perestruct_ocr_ft
pip install -r requirements.txt

# smoke test: a few optimizer steps, then stop with Ctrl-C
python train_lora.py --out runs/smoke --limit 64 --grad-checkpoint --eval-every 4 --val-blocks 8 --save-every 4

# two experiments (resumable: add --resume after an interruption); run one at a time
python train_lora.py --out runs/ft_x1   --scale 1.0 --grad-checkpoint     # 1) fine-tuning on crops as they are
python train_lora.py --out runs/ft_x1.5 --scale 1.5 --grad-checkpoint     # 2) fine-tuning on crops upscaled 1.5x

# predictions on validation; --scale must match the training run
python infer.py --no-adapter --name qwen3-vl-8b-fp-x1   --scale 1.0 --split valid     # zero-shot baselines
python infer.py --no-adapter --name qwen3-vl-8b-fp-x1.5 --scale 1.5 --split valid
python infer.py --adapter runs/ft_x1/best   --name qwen3-vl-8b-ft-x1   --scale 1.0 --split valid
python infer.py --adapter runs/ft_x1.5/best --name qwen3-vl-8b-ft-x1.5 --scale 1.5 --split valid
```

Memory: the base model is loaded in bf16 (17.5 GB of weights). Without `--grad-checkpoint` the activations of all
36 layers are kept for the backward pass and a 48 GB GPU runs out of memory on large blocks, so train with
`--grad-checkpoint`; if that is still not enough, add `--max-pixels 2000000` (use the same value in every run
and in `infer.py`) or `--load-4bit`.

The archive contains unreleased pages - keep it private.

## Merging the adapter (standalone model for quantisation)

```bash
python merge_lora.py --adapter runs/ft_x1.5/best --out merged/qwen3-vl-8b-ft-x1.5 --check 20
```

Writes bf16 safetensors + processor (about 17.5 GB) that load without peft. `--check 20` compares the merged
model with base + adapter on 20 validation blocks; expect all or nearly all outputs to be identical.
Needs one free GPU with about 20 GB. On a Mac the folder is then converted to mlx 4-bit:

```bash
mlx_vlm.convert --hf-path merged/qwen3-vl-8b-ft-x1.5 --mlx-path qwen3-vl-8b-ft-x1.5-4bit -q --q-bits 4
```

## What to send back

`runs/<name>/best` (adapter), `runs/<name>/log.jsonl` and `pred/<name>/`. In the main repository copy
`pred/<name>` to `work/ocr/<name>` and score with
`python experiments/ocr/ocr_bench.py score --splits val --models <name>`.

Run `infer.py --split test` once, for the variant chosen on validation.

## Notes

- `--scale` (crop upscaling) must be the same in training and inference.
- The fine-tuning prompt asks for one-line output with joined hyphenation, which is the gold format; the
  zero-shot baseline (`--no-adapter`) uses the benchmark prompt, as in `ocr_bench.py`.
- The scripts were checked locally only up to example encoding (processor, label masking); the training loop
  itself has not been run on a GPU yet - start with the smoke test.
