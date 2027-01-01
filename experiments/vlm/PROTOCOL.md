# Vision-language models: protocol

One request per page through OpenRouter (`vlm_bench.py`). Everything below was decided on the
**validation** pages (8 pages); the test pages are run once with the settings fixed here.
The final answers of the main runs are in `results/<model>/`.

## Common settings

| Setting      | Value                                                                                                   | Why                                                                             |
| ------------ | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| Input        | the scan as is (JPEG, about 5000x7000 px, 6-7 MB), one image per request                                | no pre-processing                                                               |
| Prompt       | `p1` (detailed instructions)                                                                            | best of three prompts on validation for both models it was tried on (see below) |
| Temperature  | 0                                                                                                       |                                                                                 |
| Answer limit | 65 000 tokens, reasoning included (16 000 for `gemma-4-31b-it`, its maximum is 16 384)                  | with 32 000 answers were cut                                                    |
| Reasoning    | the lowest mode the endpoint accepts: off -> `minimal` -> `low`                                         | see "Reasoning"                                                                 |
| Retries      | one extra attempt when the answer is empty or cut; if it fails again the page counts as an empty answer |                                                                                 |
| Parsing      | articles are separated by a line of "=" or start at a first-level heading (`# `)                        | see "Parsing"                                                                   |

## Settings that differ per model

Each row is an action without which the model gave no answer, or a setting that differs from the common ones.

| Model                     | Action                                                                                             | What happened without it                                                                                                                                                                      |
| ------------------------- | -------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `google/gemini-3.8-flash` | reasoning `low` (cannot be switched off: "Reasoning is mandatory for this endpoint")               | default reasoning: 23 448 of 31 996 tokens spent on reasoning, answer cut at the limit (1 probe page)                                                                                         |
| `qwen/qwen4-max`          | reasoning `low` requested; the model ignores it (same number of reasoning tokens as by default)    | -                                                                                                                                                                                             |
| `openai/gpt-6-luna`       | scan downscaled so that the longer side is 6400 px (Lanczos, JPEG quality 85); reasoning `minimal` | scan as is: all 8 validation pages rejected (6 with "requires 32 680-35 742 patches, exceeding the limit of 30 000", 2 with a provider error). Reasoning off: no endpoint accepts the request |
| `google/gemma-4-31b-it`   | reasoning off; only providers that honour all request parameters                                   | reasoning `low`: on all 8 validation pages the whole answer limit (16 000 tokens) went to reasoning, answers empty                                                                            |
| `qwen/qwen3.6-35b-a3b`    | reasoning off; only providers that honour all request parameters                                   | reasoning `low`: 7 of 8 validation pages empty; the provider cut the answer at about 4 000 tokens instead of the requested 65 000, all of it reasoning (often looping)                        |
| `qwen/qwen3.8-27b`        | reasoning off; only providers that honour all request parameters                                   | reasoning `low`: 2 of 8 validation pages empty (reasoning looped until the limit)                                                                                                             |
| `qwen/qwen3.6-plus`       | reasoning off; only providers that honour all request parameters                                   | reasoning `low`: 1 of 8 validation pages empty (answer contained reasoning only)                                                                                                              |

Not controlled by us: every provider downscales the image on its side. Input tokens per page (prompt
included): `gemma-4-31b-it` about 550, `gemini-3.8-flash` 1 360, `qwen3.6-35b-a3b` 1 540,
`qwen3.6-plus` 2 800, `qwen3.8-27b` 2 300-16 600 depending on the provider, `qwen4-max` 16 600,
`gpt-6-luna` 35 300 (after our downscaling).

## Reasoning

Probe on one validation page (`5.jpg`), `gemini-3.8-flash`, prompt `p1`:

| Mode                  | Answer complete  | Output tokens (reasoning) | Cost   | Article BLEU |
| --------------------- | ---------------- | ------------------------- | ------ | ------------ |
| default, limit 32 000 | no (cut)         | 31 996 (23 448)           | $0.121 | 0.667        |
| default, limit 65 000 | yes              | 51 395 (42 473)           | $0.194 | 0.689        |
| `low`, limit 65 000   | yes              | 8 914 (0)                 | $0.034 | 0.723        |
| off                   | request rejected | -                         | -      | -            |

`qwen4-max` on the same page: default and `low` both used about 11 600 reasoning tokens; the two
answers still differed (15 and 22 articles, article BLEU 0.969 and 0.819), i.e. run-to-run variation
at temperature 0 is large. Open models with reasoning `low` often loop inside the reasoning and never
start the answer (table above), hence the rule "the lowest mode the endpoint accepts".

## Prompt

Three prompts on the 8 validation pages, reasoning `low`:

| Model              | Prompt                           | Article BLEU | Article ROUGE-L | Articles reconstructed (ROUGE-L >= 0.90) | Page word recall |
| ------------------ | -------------------------------- | ------------ | --------------- | ---------------------------------------- | ---------------- |
| `qwen4-max`        | p1 detailed                      | 0.915        | 0.949           | 91.6 %                                   | 98.8 %           |
| `qwen4-max`        | p2 minimal                       | 0.783        | 0.826           | 76.5 %                                   | 93.6 %           |
| `qwen4-max`        | p3 step by step, with an example | 0.889        | 0.935           | 84.4 %                                   | 97.5 %           |
| `gemini-3.8-flash` | p1 detailed                      | 0.763        | 0.841           | 63.8 %                                   | 90.4 %           |
| `gemini-3.8-flash` | p2 minimal                       | 0.738        | 0.817           | 56.6 %                                   | 85.4 %           |
| `gemini-3.8-flash` | p3 step by step, with an example | 0.748        | 0.832           | 61.1 %                                   | 90.2 %           |

`p1` is used for all models. The prompt was not tuned separately for the other models.

## Parsing

The prompt asks for a line `=====` between articles. `qwen3.8-27b` with reasoning off wrote the
headings (`# `) but no separators, so the whole page parsed as one article. The parser therefore also starts
a new article at every first-level heading. This does not change the scores of `qwen4-max` and
`gemini-3.8-flash` on validation (identical to three decimals).

## What the metrics do not penalise

Predicted articles that match no gold article (mostly advertisements and notices that the gold
annotation leaves outside articles) do not lower the article-level scores; they do enter the
page-level scores.

## Validation results with the settings above

8 pages, 126 gold articles, prompt `p1`, one run per model (26 November 2026). "Pages with a complete
answer" counts answers that ended normally; a cut answer (the model repeats itself until the limit)
is scored as it is.

| System                      | Pages with a complete answer | Article BLEU | Article ROUGE-L | Articles reconstructed (ROUGE-L >= 0.90 / 0.95) | Article CER | Page BLEU | Page word recall / precision | Cost, 8 pages |
| --------------------------- | ---------------------------- | ------------ | --------------- | ----------------------------------------------- | ----------- | --------- | ---------------------------- | ------------- |
| `qwen/qwen4-max`            | 8                            | 0.915        | 0.949           | 91.6 % / 91.6 %                                 | 6.6 %       | 0.969     | 98.8 % / 98.7 %              | $0.72         |
| `google/gemini-3.8-flash`   | 8                            | 0.763        | 0.841           | 63.8 % / 31.5 %                                 | 16.0 %      | 0.819     | 90.4 % / 90.4 %              | $0.23         |
| `qwen/qwen3.8-27b`          | 8                            | 0.709        | 0.780           | 69.0 % / 45.9 %                                 | 23.1 %      | 0.769     | 83.0 % / 83.4 %              | $0.14         |
| `openai/gpt-6-luna`         | 8                            | 0.429        | 0.555           | 25.0 % / 14.8 %                                 | 45.9 %      | 0.289     | 44.6 % / 89.6 %              | $0.05         |
| `qwen/qwen3.6-plus`         | 7                            | 0.421        | 0.563           | 10.2 % / 7.0 %                                  | 43.3 %      | 0.455     | 67.5 % / 68.5 %              | $0.22         |
| `qwen/qwen3.6-35b-a3b`      | 3                            | 0.108        | 0.142           | 9.9 % / 8.6 %                                   | 86.5 %      | 0.130     | 23.0 % / 24.8 %              | $0.09         |
| `google/gemma-4-31b-it`     | 6                            | 0.018        | 0.086           | 0.8 % / 0.0 %                                   | 85.7 %      | 0.010     | 12.8 % / 32.0 %              | $0.02         |
| PereStruct pipeline (local) | 8                            | 0.752        | 0.836           | 59.7 % / 56.6 %                                 | 29.6 %      | 0.962     | 98.7 % / 98.3 %              | -             |

Remaining failures after the adjustments (they are part of the result, not removed):

- `qwen3.6-35b-a3b`: 5 of 8 answers cut. One provider (Darkbloom) stops at about 4 000 output tokens
  although the request asks for 65 000 and requires providers that honour the parameters; with another
  provider the model looped (295 000 characters on one page).
- `gemma-4-31b-it`: 2 of 8 answers cut at its 16 000-token maximum (repetition); 5 pages needed the retry.
- `qwen3.6-plus`: 1 of 8 answers cut at the limit (repetition, 185 000 characters).
- `gpt-6-luna`: answers end normally but contain less than half of the page text.

## Test results

15 pages, 223 gold articles, prompt `p1`, per-model settings exactly as fixed above on validation.
The pipeline row is its single final test run (detector input 1024, threshold 0.05, fine-tuned OCR
4-bit, assembly threshold 0.55).

| System                      | Pages with a complete answer | Article BLEU | Article ROUGE-L | Articles reconstructed (ROUGE-L >= 0.90 / 0.95) | Article CER | Page BLEU | Page ROUGE-L | Page word recall / precision | Cost, 15 pages |
| --------------------------- | ---------------------------- | ------------ | --------------- | ----------------------------------------------- | ----------- | --------- | ------------ | ---------------------------- | -------------- |
| `qwen/qwen4-max`            | 15                           | 0.832        | 0.878           | 79.7 % / 78.9 %                                 | 16.2 %      | 0.956     | 0.963        | 98.3 % / 97.7 %              | $1.30          |
| PereStruct pipeline (local) | 15                           | 0.776        | 0.846           | 65.0 % / 57.8 %                                 | 28.5 %      | 0.956     | 0.952        | 98.7 % / 97.5 %              | -              |
| `google/gemini-3.8-flash`   | 15                           | 0.608        | 0.711           | 35.7 % / 17.5 %                                 | 34.6 %      | 0.788     | 0.847        | 88.7 % / 88.4 %              | $0.43          |
| `qwen/qwen3.8-27b`          | 15                           | 0.418        | 0.477           | 41.6 % / 27.7 %                                 | 54.6 %      | 0.489     | 0.541        | 56.2 % / 58.7 %              | $0.26          |
| `qwen/qwen3.6-plus`         | 15                           | 0.379        | 0.541           | 3.3 % / 3.3 %                                   | 46.5 %      | 0.447     | 0.589        | 64.4 % / 70.6 %              | $0.46          |
| `openai/gpt-6-luna`         | 15                           | 0.338        | 0.475           | 12.2 % / 4.8 %                                  | 57.3 %      | 0.341     | 0.527        | 48.0 % / 86.9 %              | $0.13          |
| `qwen/qwen3.6-35b-a3b`      | 7                            | 0.011        | 0.046           | 0.0 % / 0.0 %                                   | 97.2 %      | 0.050     | 0.096        | 14.2 % / 27.9 %              | $0.07          |
| `google/gemma-4-31b-it`     | 12                           | 0.005        | 0.066           | 0.0 % / 0.0 %                                   | 87.9 %      | 0.006     | 0.067        | 12.9 % / 25.8 %              | $0.07          |

Costs include failed attempts. Total for the test run: $2.72.

Failures and things to know when reading the table (all kept in the scores):

- `qwen3.6-35b-a3b`: 7 answers cut at the limit, 1 ended with a provider error; 10 retries used.
- `gemma-4-31b-it`: 3 answers cut at its 16 000-token maximum (repetition); 7 retries used.
- `qwen3.6-plus`: 2 retries, `gpt-6-luna`: 1 retry; all final answers ended normally.
- `qwen3.8-27b`: the result depends on which provider OpenRouter routed the page to. 6 of 15 pages
  went to a provider that passes the image as about 2 300 input tokens (Nebius); on these pages the
  answer has little in common with the scan (article BLEU 0.00-0.12). The other 9 pages went to
  providers that pass about 16 500 input tokens; 7 of them score article BLEU 0.65-0.92 and 2 score
  0.06 and 0.20. We did not pin a provider (not decided on validation), so the row is the average
  over what the routing produced.
- One run per model; run-to-run variation at temperature 0 is large (see "Reasoning" and "Second run").

## Stronger models, added after the test run of the first seven: validation

Added on 26 November 2026, after the test table above already existed. Same protocol: prompt `p1`
(not re-selected), scan as is, answer limit 65 000 tokens, one retry, lowest reasoning mode the
endpoint accepts. Nothing about these models was decided from test pages.

| Model                  | Action                                                             | What happened without it                                                                   |
| ---------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------ |
| `openai/gpt-6.2-sol`   | reasoning `minimal` (the model then uses 0 reasoning tokens)       | reasoning off: rejected, "Reasoning is mandatory for this endpoint and cannot be disabled" |
| `x-ai/grok-4.7`        | reasoning `minimal` (still 3 300-16 700 reasoning tokens per page) | same rejection                                                                             |
| `google/gemini-4-neon` | reasoning `minimal` (still 1 900-14 500 reasoning tokens per page) | same rejection                                                                             |

All three accepted the full-size scan. Input tokens per page (prompt included): `gemini-4-neon`
1 389, `grok-4.7` about 3 930, `gpt-6.2-sol` about 10 200.

Validation, 8 pages, 126 gold articles, one run per model; all 24 answers ended normally, no retries:

| System                 | Article BLEU | Article ROUGE-L | Articles reconstructed (ROUGE-L >= 0.90 / 0.95) | Article CER | Page BLEU | Page ROUGE-L | Page word recall / precision | Cost, 8 pages |
| ---------------------- | ------------ | --------------- | ----------------------------------------------- | ----------- | --------- | ------------ | ---------------------------- | ------------- |
| `openai/gpt-6.2-sol`   | 0.924        | 0.951           | 93.3 % / 91.5 %                                 | 5.7 %       | 0.977     | 0.983        | 99.1 % / 99.0 %              | $0.80         |
| `google/gemini-4-neon` | 0.765        | 0.854           | 46.9 % / 26.0 %                                 | 12.7 %      | 0.791     | 0.868        | 89.4 % / 88.9 %              | $1.96         |
| `x-ai/grok-4.7`        | 0.486        | 0.634           | 16.5 % / 7.0 %                                  | 34.5 %      | 0.486     | 0.633        | 66.8 % / 77.1 %              | $0.85         |

For comparison on the same pages: `qwen4-max` 0.915 / 0.949, pipeline 0.752 / 0.836 (article BLEU /
ROUGE-L). `gpt-6.2-sol` wrote 211 articles for 126 gold ones; the 85 extra ones are not penalised at
article level (see "What the metrics do not penalise") and its page word precision is still 99.0 %.

### Stronger models: test results

15 pages, 223 gold articles, settings exactly as on validation, one run per model (26 November
2026); nothing changed or rerun afterwards. All 45 answers ended normally, no retries.

| System                 | Article BLEU | Article ROUGE-L | Articles reconstructed (ROUGE-L >= 0.90 / 0.95) | Article CER | Page BLEU | Page ROUGE-L | Page word recall / precision | Cost, 15 pages |
| ---------------------- | ------------ | --------------- | ----------------------------------------------- | ----------- | --------- | ------------ | ---------------------------- | -------------- |
| `openai/gpt-6.2-sol`   | 0.831        | 0.876           | 77.4 % / 75.7 %                                 | 17.4 %      | 0.967     | 0.968        | 98.4 % / 98.6 %              | $1.48          |
| `google/gemini-4-neon` | 0.623        | 0.740           | 28.9 % / 14.1 %                                 | 28.0 %      | 0.774     | 0.846        | 88.4 % / 87.7 %              | $3.74          |
| `x-ai/grok-4.7`        | 0.366        | 0.528           | 3.6 % / 1.1 %                                   | 47.5 %      | 0.440     | 0.573        | 62.9 % / 75.1 %              | $1.39          |

Total for this test run: $6.61. For comparison (table "Test results" above): `qwen4-max` 0.832 /
0.878, pipeline 0.776 / 0.846 (article BLEU / ROUGE-L).

On test page `38.jpg` (6 gold articles) both `gpt-6.2-sol` and
`qwen4-max` return the whole page as one article (article BLEU 0.16, page word recall 98-99 %); the
pipeline splits it into 9 (article BLEU 0.73). The page is kept in all averages.

## Confidence intervals on test (bootstrap over pages)

`experiments/score.py test`: the 15 test pages are resampled with replacement 10 000 times (fixed seed),
95 % percentile intervals. This covers the choice of pages only; each model was run once, so
run-to-run variation is not included. Computed after the test runs; no setting depends on it.

| System              | Article BLEU         | Article ROUGE-L      | Articles reconstructed (>= 0.90) | Page BLEU            |
| ------------------- | -------------------- | -------------------- | -------------------------------- | -------------------- |
| `qwen4-max`         | 0.832 [0.709, 0.928] | 0.878 [0.767, 0.960] | 79.7 % [61.4, 93.9]              | 0.956 [0.945, 0.967] |
| `gpt-6.2-sol`       | 0.831 [0.706, 0.926] | 0.876 [0.765, 0.957] | 77.4 % [59.6, 91.8]              | 0.967 [0.958, 0.975] |
| PereStruct pipeline | 0.776 [0.737, 0.816] | 0.846 [0.816, 0.877] | 65.0 % [57.1, 73.4]              | 0.956 [0.946, 0.967] |
| `gemini-4-neon`     | 0.623 [0.517, 0.718] | 0.740 [0.642, 0.824] | 28.9 % [16.1, 41.7]              | 0.774 [0.728, 0.822] |
| `gemini-3.8-flash`  | 0.608 [0.502, 0.701] | 0.711 [0.612, 0.798] | 35.7 % [22.4, 48.9]              | 0.788 [0.743, 0.834] |
| `qwen3.8-27b`       | 0.418 [0.217, 0.617] | 0.477 [0.274, 0.679] | 41.6 % [19.5, 63.6]              | 0.489 [0.278, 0.696] |
| `qwen3.6-plus`      | 0.379 [0.295, 0.466] | 0.541 [0.451, 0.625] | 3.3 % [0.0, 10.0]                | 0.447 [0.341, 0.558] |
| `grok-4.7`          | 0.366 [0.302, 0.432] | 0.528 [0.463, 0.593] | 3.6 % [1.4, 6.2]                 | 0.440 [0.339, 0.548] |
| `gpt-6-luna`        | 0.338 [0.275, 0.404] | 0.475 [0.407, 0.547] | 12.2 % [6.3, 19.5]               | 0.341 [0.230, 0.462] |
| `qwen3.6-35b-a3b`   | 0.011 [0.002, 0.028] | 0.046 [0.026, 0.076] | 0.0 %                            | 0.050 [0.005, 0.135] |
| `gemma-4-31b-it`    | 0.005 [0.004, 0.007] | 0.066 [0.048, 0.082] | 0.0 %                            | 0.006 [0.003, 0.009] |

Paired differences to the pipeline (same resampled pages for both systems):

| Difference                    | Article BLEU            | Articles reconstructed (>= 0.90) | Pages where the model is better / worse (article BLEU) |
| ----------------------------- | ----------------------- | -------------------------------- | ------------------------------------------------------ |
| `qwen4-max` - pipeline        | +0.056 [-0.076, +0.162] | +14.7 pp [-7.4, +32.2]           | 12 / 3                                                 |
| `gpt-6.2-sol` - pipeline      | +0.055 [-0.078, +0.167] | +12.3 pp [-9.3, +29.8]           | 11 / 4                                                 |
| `gemini-4-neon` - pipeline    | -0.153 [-0.260, -0.052] | -36.2 pp [-52.6, -20.1]          | 4 / 11                                                 |
| `gemini-3.8-flash` - pipeline | -0.169 [-0.277, -0.065] | -29.4 pp [-45.5, -14.5]          | 3 / 12                                                 |
| `qwen3.8-27b` - pipeline      | -0.358 [-0.570, -0.146] | -23.5 pp [-46.6, +0.1]           | 6 / 9                                                  |
| `qwen4-max` - `gpt-6.2-sol`   | +0.001 [-0.050, +0.054] | +2.4 pp [-4.7, +10.6]            | 6 / 9                                                  |

The remaining five models are below the pipeline on every page (article BLEU difference from -0.40
to -0.77, intervals far from zero).

Reading: the two best models are better than the pipeline on most pages, but their interval of the
difference includes zero, because on a few pages they collapse (e.g. the whole page returned as one
article) while the pipeline is stable (its interval is three times narrower). With 15 pages the
advantage of the two best models over the pipeline is not statistically established.

## Anthropic models: validation

Added on 28 November 2026. Same protocol: prompt `p1`, scan as is, answer limit 65 000 tokens, one retry,
lowest reasoning mode the endpoint accepts.

| Model                         | Action                                                                                                                                                                         | What happened without it                                                                    |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| `anthropic/claude-opus-5.5`   | reasoning `minimal` (0 reasoning tokens used)                                                                                                                                  | reasoning off: rejected, "Reasoning is mandatory for this endpoint and cannot be disabled"  |
| `anthropic/claude-sonnet-5.5` | reasoning `minimal`                                                                                                                                                            | same rejection                                                                              |
| `anthropic/claude-haiku-5.5`  | reasoning off                                                                                                                                                                  | -                                                                                           |
| all three                     | a scan whose file is larger than 7.5 MB is downscaled in steps of 10 % (Lanczos, JPEG 85) until it fits; on validation this is one page, `23.jpg` (7.9 MB -> 0.73 of its size) | the page was rejected: "image exceeds 10 MB maximum" (the limit applies to the base64 text) |

Input tokens per page: about 5 160 for all three.

Validation, 8 pages, 126 gold articles, one run per model:

| System                        | Article BLEU | Article ROUGE-L | Articles reconstructed (ROUGE-L >= 0.90 / 0.95) | Article CER | Page BLEU | Page word recall / precision | Cost, 8 pages |
| ----------------------------- | ------------ | --------------- | ----------------------------------------------- | ----------- | --------- | ---------------------------- | ------------- |
| `anthropic/claude-opus-5.5`   | 0.680        | 0.737           | 66.3 % / 55.0 %                                 | 29.6 %      | 0.717     | 79.7 % / 97.2 %              | $1.44         |
| `anthropic/claude-haiku-5.5`  | 0.235        | 0.359           | 10.5 % / 0.8 %                                  | 66.0 %      | 0.203     | 29.1 % / 76.8 %              | $0.02         |
| `anthropic/claude-sonnet-5.5` | 0.222        | 0.252           | 21.9 % / 19.5 %                                 | 68.9 %      | 0.231     | 25.0 % / 52.0 %              | $0.29         |

Refusals (kept in the scores as they are; the retry did not help):

- `claude-sonnet-5.5`: on 6 of 8 pages the answer is a refusal to reproduce the newspaper text verbatim
  ("Не могу выполнить эту просьбу: ... дословное воспроизведение ..."), with an offer to summarise instead.
  Two pages (`23.jpg`, `91.jpg`) were transcribed normally.
- `claude-opus-5.5`: on 2 of 8 pages (`57.jpg`, `84.jpg`) the answer was cut after 7 000-8 500 characters with
  the provider error "Output blocked by content filtering policy" (error type "refusal"), both attempts. The
  other six pages were transcribed; on them the article BLEU is 0.63-0.99.
- `claude-haiku-5.5`: one page answered with a refusal, four pages with a few thousand characters instead of the
  whole page.

### `anthropic/claude-opus-5.5`: test results

15 pages, 223 gold articles, settings exactly as on validation (reasoning `minimal`, `--max-mb 7.5`; no test
page exceeds 7.5 MB, so no scan was downscaled). One run (28 November 2026), nothing changed or rerun afterwards.
`claude-sonnet-5.5` and `claude-haiku-5.5` were not run on test.

| System                      | Article BLEU | Article ROUGE-L | Articles reconstructed (ROUGE-L >= 0.90 / 0.95) | Article CER | Page BLEU | Page ROUGE-L | Page word recall / precision | Cost, 15 pages |
| --------------------------- | ------------ | --------------- | ----------------------------------------------- | ----------- | --------- | ------------ | ---------------------------- | -------------- |
| `anthropic/claude-opus-5.5` | 0.761        | 0.819           | 71.6 % / 52.5 %                                 | 21.7 %      | 0.850     | 0.893        | 90.6 % / 95.7 %              | $3.25          |

Failure kept in the scores: on `87.jpg` the answer was cut after 5 356 characters with "Output blocked by content
filtering policy" (both attempts). The other 14 answers ended normally.

## Strict article score

Reason: the main article score lets several gold articles share one predicted article and ignores predicted
articles that no gold article takes; the comparison with parser output cut at headings showed that it does not
see over-segmentation. Definition (`evaluate.md_scores_1to1`, key `bleu_sym`): one-to-one matching of gold and
predicted articles (Hungarian algorithm on unigram F1; pairs without a common word stay unmatched), BLEU of the
matched pairs summed and divided by max(number of gold articles, number of predicted articles); mean over
pages. No parameters. A variant divided by the number of gold articles only (`bleu_1to1`, penalises merges but
not spare output) was computed as well and is kept in the JSON files; we report the main score
and `bleu_sym`. 

Known effect: text returned as a separate article that the gold does not count as an article lowers the score.

### Test (15 pages)

| System             | Article BLEU (main) | Strict article BLEU [95 %] | Reconstructed, strict | Predicted / gold |
| ------------------ | ------------------- | -------------------------- | --------------------- | ---------------- |
| `claude-opus-5.5`  | 0.761               | 0.733 [0.593, 0.852]       | 70.7 %                | 203 / 223        |
| `qwen4-max`        | 0.832               | 0.725 [0.591, 0.841]       | 70.6 %                | 250 / 223        |
| `gpt-6.2-sol`      | 0.831               | 0.723 [0.589, 0.841]       | 68.7 %                | 245 / 223        |
| `pipeline`         | 0.776               | 0.673 [0.614, 0.729]       | 59.5 %                | 202 / 223        |
| `dots`             | 0.776               | 0.627 [0.578, 0.674]       | 54.4 %                | 269 / 223        |
| `gemini-3.8-flash` | 0.608               | 0.567 [0.450, 0.672]       | 35.0 %                | 190 / 223        |
| `gemini-4-neon`    | 0.623               | 0.544 [0.424, 0.660]       | 26.4 %                | 239 / 223        |
| `paddleocr_vl`     | 0.596               | 0.450 [0.397, 0.506]       | 19.1 %                | 284 / 223        |
| `mineru`           | 0.558               | 0.441 [0.370, 0.515]       | 23.0 %                | 247 / 223        |
| `qwen3.6-plus`     | 0.379               | 0.353 [0.268, 0.441]       | 3.3 %                 | 188 / 223        |
| `qwen3.8-27b`      | 0.418               | 0.351 [0.180, 0.527]       | 35.6 %                | 155 / 223        |
| `grok-4.7`         | 0.366               | 0.318 [0.251, 0.388]       | 3.4 %                 | 242 / 223        |
| `glmocr`           | 0.391               | 0.296 [0.255, 0.344]       | 1.1 %                 | 272 / 223        |
| `gpt-6-luna`       | 0.338               | 0.283 [0.230, 0.334]       | 10.4 %                | 199 / 223        |
| `chandra`          | 0.335               | 0.277 [0.173, 0.380]       | 13.6 %                | 170 / 223        |
| `docling`          | 0.207               | 0.158 [0.123, 0.198]       | 0.0 %                 | 260 / 223        |
| `ppstructure`      | 0.167               | 0.136 [0.105, 0.165]       | 0.0 %                 | 214 / 223        |
| `marker`           | 0.170               | 0.090 [0.054, 0.134]       | 0.3 %                 | 315 / 223        |
| `tesseract`        | 0.072               | 0.040 [0.013, 0.081]       | 0.0 %                 | 21 / 223         |
| `marker_vlm`       | 0.030               | 0.014 [0.000, 0.042]       | 0.0 %                 | 11 / 223         |
| `qwen3.6-35b-a3b`  | 0.011               | 0.005 [0.001, 0.012]       | 0.0 %                 | 24 / 223         |
| `gemma-4-31b-it`   | 0.005               | 0.004 [0.003, 0.006]       | 0.0 %                 | 171 / 223        |

Paired difference to the pipeline (system - pipeline), strict article BLEU, pages won / lost:

| System            | Difference [95 %]       | Pages  |
| ----------------- | ----------------------- | ------ |
| `qwen4-max`       | +0.052 [-0.050, +0.145] | 10 / 5 |
| `gpt-6.2-sol`     | +0.050 [-0.064, +0.164] | 8 / 7  |
| `claude-opus-5.5` | +0.060 [-0.045, +0.152] | 11 / 4 |
| `dots`            | -0.046 [-0.106, +0.014] | 6 / 9  |
| `paddleocr_vl`    | -0.224 [-0.295, -0.147] | 1 / 14 |
| `mineru`          | -0.233 [-0.317, -0.146] | 2 / 13 |

### Validation (8 pages; systems run on validation)

| System             | Article BLEU (main) | Strict article BLEU [95 %] | Reconstructed, strict | Predicted / gold |
| ------------------ | ------------------- | -------------------------- | --------------------- | ---------------- |
| `qwen4-max`        | 0.915               | 0.813 [0.686, 0.931]       | 81.8 %                | 148 / 126        |
| `gpt-6.2-sol`      | 0.924               | 0.800 [0.584, 0.965]       | 81.0 %                | 211 / 126        |
| `gemini-3.8-flash` | 0.763               | 0.724 [0.600, 0.839]       | 61.1 %                | 128 / 126        |
| `gemini-4-neon`    | 0.765               | 0.704 [0.579, 0.815]       | 42.6 %                | 144 / 126        |
| `qwen3.8-27b`      | 0.709               | 0.676 [0.476, 0.821]       | 66.9 %                | 111 / 126        |
| `pipeline`         | 0.752               | 0.631 [0.510, 0.745]       | 54.7 %                | 121 / 126        |
| `claude-opus-5.5`  | 0.680               | 0.623 [0.452, 0.797]       | 62.5 %                | 114 / 126        |
| `dots`             | 0.680               | 0.507 [0.447, 0.566]       | 42.8 %                | 148 / 126        |
| `grok-4.7`         | 0.486               | 0.459 [0.343, 0.587]       | 16.4 %                | 135 / 126        |
| `paddleocr_vl`     | 0.550               | 0.400 [0.347, 0.448]       | 16.2 %                | 156 / 126        |
| `mineru`           | 0.509               | 0.396 [0.355, 0.442]       | 18.9 %                | 129 / 126        |
| `gpt-6-luna`       | 0.429               | 0.382 [0.355, 0.411]       | 23.5 %                | 116 / 126        |
| `qwen3.6-plus`     | 0.421               | 0.361 [0.217, 0.519]       | 9.6 %                 | 111 / 126        |
| `glmocr`           | 0.368               | 0.277 [0.237, 0.320]       | 0.6 %                 | 145 / 126        |
| `chandra`          | 0.376               | 0.260 [0.141, 0.377]       | 10.9 %                | 128 / 126        |
| `docling`          | 0.248               | 0.177 [0.112, 0.239]       | 0.0 %                 | 166 / 126        |
| `qwen3.6-35b-a3b`  | 0.108               | 0.102 [0.001, 0.302]       | 9.9 %                 | 37 / 126         |
| `marker`           | 0.142               | 0.072 [0.054, 0.088]       | 0.3 %                 | 168 / 126        |
| `ppstructure`      | 0.093               | 0.069 [0.051, 0.087]       | 0.0 %                 | 120 / 126        |
| `tesseract`        | 0.070               | 0.026 [0.009, 0.057]       | 0.0 %                 | 9 / 126          |
| `gemma-4-31b-it`   | 0.018               | 0.017 [0.002, 0.045]       | 0.8 %                 | 93 / 126         |
| `marker_vlm`       | 0.000               | 0.000 [0.000, 0.000]       | 0.0 %                 | 0 / 126          |

| System            | Difference to the pipeline [95 %] | Pages |
| ----------------- | --------------------------------- | ----- |
| `qwen4-max`       | +0.182 [-0.001, +0.376]           | 6 / 2 |
| `gpt-6.2-sol`     | +0.169 [-0.047, +0.381]           | 6 / 2 |
| `claude-opus-5.5` | -0.008 [-0.171, +0.117]           | 6 / 2 |
| `dots`            | -0.124 [-0.257, +0.002]           | 3 / 5 |
| `paddleocr_vl`    | -0.231 [-0.311, -0.153]           | 0 / 8 |
| `mineru`          | -0.234 [-0.321, -0.137]           | 1 / 7 |

## Small VLM: whole page against blocks

One model, `mlx-community/Qwen3-VL-8B-Instruct-4bit`, run locally in three ways. Intervals: paired bootstrap over pages, 10,000 resamples, seed 0.

| Variant    | Input                                                                                       | Fine-tuned | Run                                                                |
| ---------- | ------------------------------------------------------------------------------------------- | ---------- | ------------------------------------------------------------------ |
| page       | whole scan, prompt p1 (the prompt of the API models)                                        | no         | run locally with MLX, `work/vlm/local__qwen3-vl-8b/p1_mp11_rp1.1/` |
| blocks     | blocks of the detector, crops ×1.5, prompt of the fine-tuned recogniser; assembly unchanged | no         | `evaluate.py --ocr local-fp`, `work/perestruct/<split>_base/`      |
| blocks, FT | the same                                                                                    | yes        | main pipeline run                                                  |

Settings of the whole-page variant were fixed on ONE validation page (5.jpg) before any other page was run:
4 MP → article BLEU 0.077 (loop to the token limit); 11.29 MP → 0.308 (loop); 11.29 MP + repetition penalty 1.1 → 0.637
(answer ended). Limit 16,000 output tokens. Nothing else was tried. Test was run once.

| Split | Variant    | Article BLEU [95 %]  | Strict BLEU | Reconstructed | Page BLEU | Page word recall | Pred / gold |
| ----- | ---------- | -------------------- | ----------- | ------------- | --------- | ---------------- | ----------- |
| val   | page       | 0.599 [0.483, 0.706] | 0.490       | 39.3 %        | 0.586     | 73.6 %           | 161 / 126   |
| val   | blocks     | 0.731 [0.680, 0.783] | 0.611       | 59.7 %        | 0.934     | 97.4 %           | 121 / 126   |
| val   | blocks, FT | 0.752 [0.697, 0.811] | 0.631       | 59.7 %        | 0.962     | 98.7 %           | 121 / 126   |
| test  | page       | 0.486 [0.366, 0.599] | 0.405       | 32.4 %        | 0.510     | 67.6 %           | 265 / 223   |
| test  | blocks     | 0.749 [0.710, 0.790] | 0.649       | 60.4 %        | 0.924     | 97.2 %           | 203 / 223   |
| test  | blocks, FT | 0.776 [0.737, 0.816] | 0.673       | 65.0 %        | 0.956     | 98.7 %           | 202 / 223   |

Paired differences on test (pages won / lost):

| Difference         | Article BLEU                    | Strict BLEU             | Page word recall                 |
| ------------------ | ------------------------------- | ----------------------- | -------------------------------- |
| blocks − page      | +0.263 [+0.138, +0.400], 13 / 2 | +0.244 [+0.121, +0.372] | +29.6 pts [+21.4, +38.7], 15 / 0 |
| blocks FT − blocks | +0.027 [+0.015, +0.042], 14 / 1 | +0.024 [+0.015, +0.036] | +1.5 pts [+1.2, +1.9], 15 / 0    |

On validation: blocks − page +0.132 [+0.036, +0.223] (strict +0.121 [−0.005, +0.269]); FT − blocks +0.021 [+0.008, +0.031].
End-to-end block CER (one-to-one blocks, test): 2.12 % without fine-tuning, 1.76 % with.

Caveats.

- The whole-page answer hit the 16,000-token limit on 7 of 23 pages (val 91; test 21, 33, 52, 81, 83, 110); on five of them
  27–84 % of the long lines are repeats, i.e. the loop came back despite the penalty. The setting was chosen on one page
  and was not retuned. On the pages where the answer ended by itself (9 test pages) the whole page gives article BLEU
  0.557 and word recall 71.7 %, the block variant on the same pages 0.745 and 97.5 %: the gap is not only the loops.
- The block variant uses the detector and the assembly models trained on our data; only the recogniser is off the shelf.
  The experiment isolates the input given to the VLM, not "a pipeline without training".
- The block prompt is the one written for the fine-tuned model; the base model was not given a prompt search.
- The base 8B on the whole page at 11 MP (recall 67.6 %) is not worse than the 27–35B open models called through the API
  (56.2 %, 14.2 %, 12.9 %); those ran with the provider's image handling, so the two are not a controlled comparison.
- 4-bit quantisation in all three variants.

## Second run of the three leading VLMs on test

Purpose: run-to-run variation. Settings identical to the first run (`--run 2`; the only difference: request timeout 900 s
instead of 600 s for `qwen4-max`).  Cost: $1.36 + $1.42 + $3.28 = $6.06. The main tables keep the first run.

| Model             | Article BLEU, run 1 → 2 | Strict BLEU, 1 → 2 | Page BLEU, 1 → 2 | Mean / max difference per page (article BLEU) |
| ----------------- | ----------------------- | ------------------ | ---------------- | --------------------------------------------- |
| `qwen4-max`       | 0.832 → 0.851           | 0.725 → 0.753      | 0.956 → 0.958    | 0.030 / 0.263                                 |
| `gpt-6.2-sol`     | 0.831 → 0.820           | 0.723 → 0.687      | 0.967 → 0.906    | 0.079 / 0.354                                 |
| `claude-opus-5.5` | 0.761 → 0.777           | 0.733 → 0.742      | 0.850 → 0.850    | 0.024 / 0.191                                 |

`gpt-6.2-sol`, run 2: on one page the word recall fell by 71 points. `claude-opus-5.5`: `87.jpg` was again cut with the
content-filter message (both attempts), as in run 1.
