# Open-source document parsers on the benchmark: protocol

## Question

How far does a ready-made open document parser get on the article reconstruction task, given the scan as is?
None of the parsers found (survey of 29 November 2026) groups blocks into articles, so the article level needs a
rule that we add. The page level (text of the whole page) needs no rule and is the parsers' own task.

## Settings fixed before validation

- Input: the page scan as is (about 5146 x 7075 px). No tiling, no rescaling by us.
- Default settings of every parser. The only choices made: the Russian / East-Slavic recognition model where the
  default one does not read Russian (Tesseract `rus`, Docling RapidOCR `cyrillic`, PP-StructureV3
  `eslav_PP-OCRv5_mobile_rec`), and the official local route for Apple Silicon where one exists.
- One run per page. A page that fails is scored as empty. A limit of one hour per page was added during the
  validation run after one hang (see below) and applies to every parser.
- Pages of the 17 unreleased scans are never processed (asserted in the code); only the 8 validation and
  15 test pages were sent anywhere, and only to our own server.

## Article rule (ours, the same for all parsers)

The page Markdown is cut before headings: `h1` cuts before first-level headings only, `any` before a heading of
any level. Before scoring, HTML tags and image links are removed and words hyphenated at a line break are
joined (`perestruct.textpost.join_lines`, the rule of the pipeline). The rule is chosen on validation per
parser. Result: `any` is better for every parser (Tesseract has no headings, both rules coincide), so `any` is
used on test for all. The test pages were run before scoring but scored only after this choice.

dots.mocr returns a JSON list of layout elements; it is turned into Markdown as in its official output without
page headers and footers: `Page-header`, `Page-footer`, `Picture` are dropped, `Title` becomes `# `,
`Section-header` becomes `## `. So for dots.mocr every `Title` or `Section-header` starts an article.

What the rule does not do: it never joins text that is not consecutive in the parser's output. An article is a
run of text between two headings in the parser's reading order.

## Systems

| Name in code   | System, version                                                                                | How it was run                                                                          |     |
| -------------- | ---------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | --- |
| `tesseract`    | Tesseract 5.5.4, `rus` from tessdata_best                                                      | `tesseract -l rus`                                                                      |     |
| `docling`      | Docling 2.154.0, RapidOCR Cyrillic                                                             | `docling convert --ocr-engine rapidocr --ocr-lang cyrillic`                             |     |
| `marker`       | Marker 2.2.1 / Surya 0.24.0, default mode (`fast` without CUDA)                                | `marker_single`                                                                         |     |
| `marker_vlm`   | same, `--mode accurate`                                                                        | `marker_single --mode accurate`                                                         |     |
| `mineru`       | MinerU 4.2.3, tier `standard` (MinerU2.5-Pro VLM through llama.cpp)                            | `mineru-kit parse --tier standard`                                                      |     |
| `glmocr`       | GLM-OCR SDK, `mlx-community/GLM-OCR-bf16`, cloud mode off                                      | `glmocr parse` + local `mlx_vlm.server`                                                 |     |
| `dots`         | dots.mocr, `mlx-community/dots.mocr-bf16`, prompt `prompt_layout_all_en`, official pixel limit | `mlx_page.py`                                                                           |     |
| `chandra`      | Chandra OCR 2, default token limit                                                             | `chandra --method hf`                                                                   |     |
| `paddleocr_vl` | PaddleOCR-VL 1.6 (PaddleOCR 3.7.0, PaddlePaddle 3.2.1, PaddleX 3.7.2)                          | `PaddleOCRVL(pipeline_version="v1.6")`, recognition through vLLM 0.34.0 started by hand |     |
| `ppstructure`  | PP-StructureV3 (same package)                                                                  | `PPStructureV3(text_recognition_model_name="eslav_PP-OCRv5_mobile_rec")`                |     |

## Environments

The parsers are not installed by the `requirements.txt` of the repository. Each one has to be installed separately, by the
instructions of its authors, in the version given in the table above. `parsers_bench.py` expects:

| Parser                        | Location                                                                                    |
| ----------------------------- | ------------------------------------------------------------------------------------------- |
| `tesseract`                   | `tesseract` on the path, `rus.traineddata` from tessdata_best in `work/parsers/tessdata/`   |
| `docling`                     | `work/parsers/envs/docling`                                                                 |
| `marker`, `marker_vlm`        | `work/parsers/envs/marker`                                                                  |
| `mineru`                      | `work/parsers/envs/mineru`                                                                  |
| `chandra`                     | `work/parsers/envs/chandra`                                                                 |
| `glmocr`                      | `work/parsers/envs/glmsdk`; `mlx_vlm.server` with `mlx-community/GLM-OCR-bf16` on port 8091 |
| `dots`                        | `work/parsers/envs/mlx` with `mlx-vlm`                                                      |
| `paddleocr_vl`, `ppstructure` | CUDA machine, scripts in `server/`                                                          |

The GLM-OCR configuration and the dots.mocr prompt are in `configs/`. For the scripts in `server/`, put the page scans into
`server/images/` and copy the resulting JSON files to `work/parsers/paddleocr_vl/` and `work/parsers/ppstructure/`.

## Results

Cut rule `any`. Article level: mean over gold articles of a page, then over pages. Reconstructed: ROUGE-L >= 0.90
with a predicted article that is not closer to another gold one.

### Validation (8 pages, 126 gold articles)

| System              | Article BLEU (`h1`) | Article BLEU (`any`) | Reconstructed | Page BLEU | Page word recall / precision | s / page |
| ------------------- | ------------------- | -------------------- | ------------- | --------- | ---------------------------- | -------- |
| dots.mocr           | 0.084               | 0.680                | 54.0 %        | 0.867     | 93.9 % / 93.6 %              | 186      |
| PaddleOCR-VL 1.6    | 0.214               | 0.550                | 19.4 %        | 0.750     | 88.3 % / 88.4 %              | 7        |
| MinerU              | 0.283               | 0.509                | 23.0 %        | 0.816     | 93.6 % / 91.0 %              | 27       |
| Chandra OCR 2       | 0.082               | 0.376                | 14.3 %        | 0.442     | 58.1 % / 68.1 %              | 336      |
| GLM-OCR             | 0.150               | 0.368                | 0.8 %         | 0.511     | 74.1 % / 72.7 %              | 120      |
| Docling             | 0.040               | 0.248                | 0.0 %         | 0.395     | 64.9 % / 70.8 %              | 27       |
| Marker (default)    | 0.047               | 0.142                | 0.8 %         | 0.464     | 81.4 % / 75.7 %              | 6        |
| PP-StructureV3      | 0.052               | 0.093                | 0.0 %         | 0.111     | 29.7 % / 66.0 %              | 138      |
| Tesseract           | 0.070               | 0.070                | 0.0 %         | 0.685     | 88.3 % / 84.5 %              | 27       |
| Marker (`accurate`) | 0.000               | 0.000                | 0.0 %         | 0.000     | -                            | 96       |
| PereStruct pipeline | -                   | 0.752                | 59.7 %        | 0.962     | 98.7 % / -                   | -        |

### Test (15 pages, 223 gold articles), one run

| System              | Article BLEU | Article ROUGE-L | Reconstructed (0.90 / 0.95) | Article CER | Page BLEU | Page word recall / precision | s / page |
| ------------------- | ------------ | --------------- | --------------------------- | ----------- | --------- | ---------------------------- | -------- |
| PereStruct pipeline | 0.776        | 0.846           | 65.0 % / 57.8 %             | 28.5 %      | 0.956     | 98.7 % / 97.5 %              | -        |
| dots.mocr           | 0.776        | 0.858           | 66.9 % / 47.3 %             | 19.0 %      | 0.837     | 93.9 % / 89.5 %              | 194      |
| PaddleOCR-VL 1.6    | 0.596        | 0.749           | 24.4 % / 4.4 %              | 30.9 %      | 0.728     | 88.2 % / 86.0 %              | 6        |
| MinerU              | 0.558        | 0.694           | 29.0 % / 16.8 %             | 47.5 %      | 0.779     | 91.9 % / 88.3 %              | 31       |
| GLM-OCR             | 0.391        | 0.586           | 1.1 % / 0.0 %               | 49.6 %      | 0.477     | 73.7 % / 67.8 %              | 130      |
| Chandra OCR 2       | 0.335        | 0.440           | 16.4 % / 5.4 %              | 58.0 %      | 0.376     | 51.1 % / 52.4 %              | 354      |
| Docling             | 0.207        | 0.328           | 0.0 % / 0.0 %               | 75.2 %      | 0.309     | 57.4 % / 65.6 %              | 27       |
| Marker (default)    | 0.170        | 0.302           | 0.4 % / 0.4 %               | 82.6 %      | 0.418     | 75.7 % / 71.1 %              | 7        |
| PP-StructureV3      | 0.167        | 0.375           | 0.0 % / 0.0 %               | 58.4 %      | 0.198     | 39.6 % / 69.9 %              | 139      |
| Tesseract           | 0.072        | 0.135           | 0.0 % / 0.0 %               | 97.5 %      | 0.566     | 82.5 % / 77.8 %              | 30       |
| Marker (`accurate`) | 0.030        | 0.040           | 0.0 % / 0.0 %               | 97.8 %      | 0.044     | 4.8 % / 6.3 %                | 82       |

### Pipeline and dots.mocr: bootstrap over pages (10 000 resamples, 95 %, paired difference dots.mocr - pipeline)

| Metric, test        | Pipeline             | dots.mocr            | Difference              | Pages won / lost by dots.mocr |
| ------------------- | -------------------- | -------------------- | ----------------------- | ----------------------------- |
| Article BLEU        | 0.776 [0.737, 0.816] | 0.776 [0.736, 0.816] | -0.001 [-0.062, +0.062] | 7 / 8                         |
| Article ROUGE-L     | 0.846 [0.816, 0.877] | 0.858 [0.826, 0.889] | +0.012 [-0.036, +0.061] | 7 / 8                         |
| Reconstructed, 0.90 | 65.0 % [57.1, 73.4]  | 66.9 % [56.7, 76.2]  | +1.9 [-9.5, +13.6]      | 7 / 7                         |
| Article CER         | 28.5 % [22.3, 34.7]  | 19.0 % [14.3, 23.6]  | -9.4 [-18.9, -0.5]      | 11 / 4                        |
| Page BLEU           | 0.956 [0.946, 0.967] | 0.837 [0.791, 0.879] | -0.119 [-0.160, -0.082] | 0 / 15                        |
| Page word recall    | 98.7 % [98.1, 99.2]  | 93.9 % [92.1, 95.5]  | -4.8 [-6.5, -3.4]       | 0 / 15                        |

Validation (8 pages): article BLEU 0.752 against 0.680, difference -0.073 [-0.190, +0.040]; page BLEU difference
-0.095 [-0.133, -0.060]. Only page sampling is covered; both systems have one run.

### What happens to the gold articles on test (`experiments/outcomes.py`, share of 223)

| System              | ok     | text  | merged | split  | partial | missing | predicted / gold | extra text |
| ------------------- | ------ | ----- | ------ | ------ | ------- | ------- | ---------------- | ---------- |
| PereStruct pipeline | 62.3 % | 3.1 % | 30.9 % | 2.7 %  | 0.4 %   | 0.4 %   | 202 / 223        | 3.8 %      |
| dots.mocr           | 65.5 % | 6.3 % | 13.5 % | 5.4 %  | 7.2 %   | 2.2 %   | 269 / 223        | 13.9 %     |
| PaddleOCR-VL 1.6    | 21.1 % | 9.9 % | 9.9 %  | 11.2 % | 46.2 %  | 1.8 %   | 284 / 223        | 22.3 %     |
| MinerU              | 28.7 % | 6.7 % | 20.2 % | 14.8 % | 27.8 %  | 1.8 %   | 247 / 223        | 18.7 %     |

Share reconstructed by the number of columns an article spans (test: 168 / 34 / 21 articles): pipeline
59 / 76 / 67 %, dots.mocr 67 / 65 / 57 %. Validation (87 / 25 / 14): pipeline 62 / 64 / 57 %, dots.mocr
64 / 56 / 21 %. Intervals for these groups were not computed; the groups are small.

## Failures and deviations, all kept in the scores unless stated

- Marker `accurate`: empty answer ("Layout parse failed") on all 8 validation and 14 of 15 test pages; it works
  on a crop of a page, so this is a failure on the full newspaper page.
- MinerU: one hang on validation page `106.jpg` (no CPU use for 1 h 52 min, stopped by hand). Retried once after
  the run, finished in 33 s; the retry is the reported result. No failures on test.
- PP-StructureV3: cannot run on the Mac (63 GB peak memory on one page). On the server the first attempt at
  `5.jpg` failed with a GPU out-of-memory error because a GPU busy with another model was selected; rerun once
  on a free GPU, the rerun is the reported result. It downsizes the scans itself (`max_side_limit` 4000).
- PaddleOCR-VL 1.6: the built-in Paddle engine did not finish one page in a night; the recognition model was
  served by vLLM instead (official route; started with `vllm serve` directly, flags
  `--trust-remote-code --trust-request-mm-kwargs`, not with PaddleOCR's own launcher). Pipeline settings are
  the defaults.
- Chandra OCR 2: with a 32 000-token limit it looped on the trial page; the default limit (12 384) is used.
- During the trial of single pages Marker was once started while Chandra was running; no timing from that
  moment is reported.

## Limits of the comparison

-  The metric does not penalise spare predicted articles
  (see "predicted / gold" and "extra text" above), which favours systems that cut more often.
- One run per system, 15 test pages.
