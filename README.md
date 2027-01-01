[![arXiv](https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv&logoColor=red)](http://arxiv.org/abs/2606.07661)

# PereStruct-Bench: a benchmark for article-level reconstruction of historical newspaper pages

This repository contains:

* **PereStruct-Bench, a benchmark**: scanned pages of Soviet newspapers of 1934-1969 (*Pravda*, *Izvestiya*, *Vechernyaya Moskva*, *Literaturnaya Gazeta*, *Moskovsky Komsomolets*) with block boxes and types, human-revised text of every block, expert block-to-article mappings and the reading order inside every article;
* **PereStruct, a modular system** that runs locally and turns a page scan into its articles: layout detection, block recognition with a fine-tuned 8B vision-language model, and pairwise block linkage.

The task: the input is the page scan alone, the output is the list of the articles of the page as text. Systems are scored on the text of the articles.

![PereStruct predictions](media/predictions.jpg)

## Results

Test part: 15 pages, 223 reference articles, one run per system; every setting was chosen on the 8 validation pages. *Article BLEU* compares every reference article with the most similar predicted article; *strict article BLEU* matches articles one to one and also penalises merged and spare articles.

| System                         | Kind           | Article BLEU | Strict article BLEU | Articles reconstructed | Page BLEU |
|:------------------------------ |:-------------- | ------------:| -------------------:| ----------------------:| ---------:|
| Qwen4-Max                      | VLM            | 0.832        | 0.725               | 79.7 %                 | 0.956     |
| GPT-6.2 Sol                    | VLM            | 0.831        | 0.723               | 77.4 %                 | 0.967     |
| **PereStruct**                 | modular, local | 0.776        | 0.673               | 65.0 %                 | 0.956     |
| dots.mocr + heading cut        | parser, local  | 0.776        | 0.627               | 66.9 %                 | 0.837     |
| Claude Opus 5.5                | VLM            | 0.761        | 0.733               | 71.6 %                 | 0.850     |
| Gemini 4 Neon                  | VLM            | 0.623        | 0.544               | 28.9 %                 | 0.774     |
| Gemini 3.8 Flash               | VLM            | 0.608        | 0.567               | 35.7 %                 | 0.788     |
| PaddleOCR-VL 1.6 + heading cut | parser, local  | 0.596        | 0.450               | 24.4 %                 | 0.728     |
| MinerU + heading cut           | parser, local  | 0.558        | 0.441               | 29.0 %                 | 0.779     |

The full table (eleven VLMs, ten parsers), confidence intervals, settings of every run and the failures are in
[experiments/vlm/PROTOCOL.md](experiments/vlm/PROTOCOL.md) and [experiments/parsers/PROTOCOL.md](experiments/parsers/PROTOCOL.md).
PereStruct and dots.mocr cannot be separated on 15 pages (difference in article BLEU -0.001, 95 % interval [-0.062, +0.062]).

![Reconstruction curve](media/fig_reconstruction_curve_test_log.png)

## The system

1. **Layout detection.** DocLayout-YOLO, adapted on 1,426 Soviet newspaper pages and fine-tuned on the training pages of the benchmark.
2. **Text recognition.** Every title and text block is read separately by Qwen3-VL-8B fine-tuned on block crops; the output is cleaned by fixed rules only, with no language-model correction.
3. **Article assembly.** A gradient-boosted classifier scores every pair of blocks (TF-IDF of the texts, geometry, a visual embedding of the crop covering both blocks, printed separator rules); average-linkage clustering forms the articles and a second pairwise model orders the blocks inside an article.

![Pipeline](media/fig_pipeline.png)

## Datasets

* **PereStruct-Bench** (`perestruct_benchmark/`): 93 public pages, split into 70 training, 8 validation and 15 test pages (`split.json`). The data are released under CC BY 4.0.
* **Layout corpus**: 599 public pages in YOLO format for detector pre-training, on [Zenodo](https://zenodo.org/records/20607645).

![PereStruct Benchmark](media/bench.jpg)

## Project structure

```text
PereStruct/
├── perestruct/                  # the system
│   ├── yolo.py                  # layout detection
│   ├── ocr.py                   # block recognition (local MLX model, or a vLLM server)
│   ├── textpost.py              # rule-based clean-up of the recognised text
│   ├── features.py              # geometric features, text normalisation
│   ├── assemble.py              # article assembly and reading order
│   ├── separators.py            # printed separator rules
│   ├── visualize.py             # picture of a page with its articles
│   ├── pipeline.py              # the whole pipeline
│   └── model/                   # detector and assembly models
├── perestruct_benchmark/
│   ├── images/                  # page scans (.jpg)
│   ├── dataset.json             # annotation
│   └── split.json               # train / validation / test pages
├── experiments/                 # training, evaluation and run protocols
│   ├── score.py                 # scores of every system in results/
│   ├── outcomes.py              # what happens to every reference article (reconstructed, text errors, merged, split, lost)
│   ├── export.py                # writes the answers of a system in the format of results/
│   ├── system/                  # PereStruct on the benchmark pages
│   ├── vlm/                     # vision-language models: runs, PROTOCOL.md
│   ├── parsers/                 # open-source parsers: runs, PROTOCOL.md
│   └── assembly/, detector/, ocr/   # training and evaluation of the stages
├── results/                     # final answers of all systems on the validation and test pages
│   └── <system>/<page>.md       # predicted articles of one page, separated by a line "====="
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/makSShandybo/PereStruct
cd PereStruct
conda create -n perestruct python=3.12
conda activate perestruct
pip install -r requirements.txt
```

No API key is needed for the default configuration.

The weights of the fine-tuned recogniser are on Hugging Face: [makSShan/PereStruct](https://huggingface.co/makSShan/PereStruct). Download the 4-bit MLX build and point `PERESTRUCT_OCR_MODEL` to it:

```bash
hf download makSShan/PereStruct --include "qwen3-vl-8b-ft-x1.5-mlx-4bit/*" --local-dir weights
export PERESTRUCT_OCR_MODEL=$PWD/weights/qwen3-vl-8b-ft-x1.5-mlx-4bit
```

The detector and the assembly models are in `perestruct/model/`.

## Usage

```python
from perestruct import parse_papers

pages = parse_papers(
    images_dir="./data/newspapers",   # folder with page scans (.jpg)
    output_dir="./output",            # final JSON and visualisations
    keep_intermediate=False,          # True keeps the JSON of every stage
)
```

Recognition back ends (`ocr_backend`):

* `"local-ft"` (default): the fine-tuned Qwen3-VL-8B, 4-bit MLX build, on Apple Silicon. The path to the weights is taken from `PERESTRUCT_OCR_MODEL` (default `perestruct/model/qwen3-vl-8b-ft-x1.5-4bit`).
* `"local"`: the same open model without fine-tuning.
* On a CUDA machine the fine-tuned model can be served with vLLM and called through `perestruct.ocr.run_ocr_server`.

## Output format

The final JSON file is a list of pages; every title and text block has the recognised text, the article it belongs to and its position in the article:

```json
[
  {
    "img_path": "/abs/path/to/image.jpg",
    "labels": [
      {
        "index": 0,
        "box_type": "title",
        "box_coord": {"x1": 0.1, "y1": 0.1, "x2": 0.9, "y2": 0.2},
        "text": "recognised text",
        "text_clean": "text after rule-based clean-up",
        "article_id": 0,
        "order": 0
      }
    ]
  }
]
```

## Benchmark format

`perestruct_benchmark/dataset.json` has the fields `note` and `pages`. A page:

```json
{
  "img_path": "1.jpg",
  "w": 4958,
  "h": 6808,
  "split": "train",
  "public": true,
  "labels": [
    {
      "index": 0,
      "box_coord": {"x1": 0.846718, "y1": 0.53378, "x2": 0.980564, "y2": 0.62904},
      "box_type": "plain text",
      "article": "15",
      "text": "raw recognition output with line breaks",
      "text_clean": "reference text of the block"
    }
  ],
  "articles": {
    "15": [89, 73, 15, 0, 29, 87]
  }
}
```

* `box_coord`: normalised coordinates, (0, 0) is the top-left corner; pixels are `x1 * w`, `y1 * h`.
* `box_type`: `title`, `plain text`, `figure`, `figure_caption` and a few rare types.
* `article`: identifier of the article of the block; `?` marks blocks that belong to no article.
* `text`: the raw OCR output the annotation started from, with line breaks.
* `text_clean`: the reference text, human-revised: running text without the line breaks of the print.
* `articles`: for every article, the indices of its blocks **in reading order**.
* `split`: `train`, `val` or `test`.

## Results of all systems

`results/` holds the final answer of every system for every validation and test page, all in one format: `results/<system>/<page>.md` is the list of predicted articles of the page, separated by a line `=====` (headlines as Markdown headings). For the parsers the page Markdown is already cut into articles before every heading. The folder covers the 21 systems of the main comparison; additional runs are described in the protocols.

```bash
python experiments/score.py test                 # all systems: article BLEU, strict article BLEU with intervals, page scores
python experiments/score.py test perestruct      # one system
python experiments/outcomes.py test              # outcome of every reference article for the leading systems
```

`outcomes.py` prints six classes: `ok` (reconstructed), `text` (text errors), `merged`, `split`, and `partial` and `missing`, which the paper reports together as lost.

To compare a new system, write its answers to `results/<name>/` in the same format and run `score.py`.

```bash
python experiments/system/evaluate.py run --split test && python experiments/export.py perestruct --split test
python experiments/vlm/vlm_bench.py run --model qwen/qwen4-max --split test --reasoning low     # needs OPENROUTER_API_KEY
python experiments/export.py vlm --split test --run qwen__qwen4-max/p1_rlow --name qwen4-max
python experiments/parsers/parsers_bench.py run --parser dots --split test && python experiments/export.py parser --split test --run dots --name dots.mocr
```

The open-source parsers are not installed by `requirements.txt`: each of them needs its own environment, which has to be prepared separately by the instructions of its authors. The expected locations and versions are listed in [experiments/parsers/PROTOCOL.md](experiments/parsers/PROTOCOL.md).

Training code: `experiments/detector/` (detector fine-tuning), `experiments/ocr/server/` (LoRA fine-tuning of the recogniser), `experiments/assembly/` (pair classifiers, reading order). The released models were trained on 87 pages; 17 of them cannot be released, so retraining on the public data uses 70 pages and will not reproduce the weights exactly. The detector checkpoint from before the fine-tuning on the benchmark is not included; the final detector is `perestruct/model/layout_detector.pt`.

## YOLO Training Data

Pre-processed dataset for pre-training the layout detection model (DocLayout-YOLO) is available on Zenodo:

**Download:** [https://zenodo.org/records/20607645]

The dataset is already split into `train/`, `val/`, and `test/` folders and formatted for YOLO training:

```
yolo_dataset/
├── dataset.yaml         # Classes description 
├── train/
│   ├── images/          # .jpg files
│   └── labels/          # .txt files (YOLO format: class x_center y_center width height)
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

![Yolo](media/yolo.jpg)
**PereStruct fine-tuned YOLO Predictions**

## Data Requirements

* **Images:** `.jpg`, `.jpeg` formats.
* **Text Language:** Russian (Soviet press).

## License

The code and the detector and assembly models of this repository are released under the GNU Affero General Public License v3.0 (see `LICENSE`); the layout detector builds on DocLayout-YOLO, which is distributed under the same licence. The fine-tuned recogniser on Hugging Face is released under Apache-2.0, the licence of its base model.

The benchmark data in `perestruct_benchmark/` (page scans and annotation) are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): they may be used, shared and adapted freely, with attribution (please cite the paper).
