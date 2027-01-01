# Training the pair classifiers and the reading-order model

Run from the root of the repository. Intermediate files go to `work/`.

```bash
pip install -r requirements.txt psutil

# pair samples and separator rules
python experiments/assembly/classifier.py pairs
python experiments/assembly/classifier.py lines

# visual embeddings: the sampled pairs for training, all pairs of the validation and test pages for evaluation
python experiments/assembly/embed_pairs.py --weights perestruct/model/layout_detector.pt --out work/emb \
    --needed work/clf/needed_pairs.json --all-pairs-for --device cuda
python experiments/assembly/embed_pairs.py --weights perestruct/model/layout_detector.pt --out work/emb_full \
    --pages val test --device cuda

# models: {text, title} x {visual, novisual}, without and with separator rules
python experiments/assembly/classifier.py train --emb work/emb
python experiments/assembly/classifier.py train --emb work/emb --sep

# assembly quality; the variant and the threshold are chosen on validation
for v in novisual novisual_sep visual visual_sep; do
  python experiments/assembly/eval_assembly.py --variant $v --emb work/emb_full --splits val test --thetas 0.4 0.5 0.55 0.6 0.7
done
```

The reading-order model uses the same texts and embeddings:

```bash
python experiments/assembly/reading_order.py train --sep --emb work/emb
python experiments/assembly/reading_order.py eval --sep --emb work/emb_full --splits val test
```

## Memory

The features are 2 x 15 000 TF-IDF columns and about 600 dense ones, the trees have a depth of 10-12. XGBoost keeps a
histogram per tree node, about 125 MB each, so run one training process at a time. Options of `classifier.py train`:

- `--mem-limit-gb N` stops the process above this resident memory (default 22);
- `--max-cached-hist-node 64` caps the cached histograms without changing the model;
- `--max-bin 64` cuts memory about four times and changes the model slightly;
- `--device cuda` trains on a GPU;
- `--n-jobs N` limits the CPU threads.
