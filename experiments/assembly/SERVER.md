# Pair classifiers and article assembly on a server

Everything is precomputed: pair samples, detector "continuity embeddings" for the sampled pairs (`work/emb`)
and for all pairs of the val/test pages (`work/emb_full`), separator rules (`work/sep/lines.json`).
No images and no detector weights are needed.

```bash
tar xf perestruct_assembly.tar && cd perestruct_assembly
pip install numpy scipy scikit-learn xgboost nltk pymorphy3 opencv-python-headless torch tqdm
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"

# 8 models: {text, title} x {visual, novisual} x {base, +separator rules}; run ONE process at a time
python experiments/assembly/classifier.py train --emb work/emb
python experiments/assembly/classifier.py train --emb work/emb --sep

# assembly quality; threshold and variant are chosen on val
cd experiments/assembly
for v in novisual novisual_sep visual visual_sep; do
  python eval_assembly.py --variant $v --emb ../../work/emb_full --splits val test --thetas 0.4 0.5 0.6 0.7
done
```

## Memory

Features: 2 x 15 000 TF-IDF + ~600 dense columns, trees of depth 10-12, `tree_method=hist`. XGBoost keeps a
histogram of (features x 256 bins) per tree node, about 125 MB per node here, so memory grows to tens or
hundreds of GB. Three such processes in parallel exhausted a 36 GB laptop (about 200 GB with swap).
The footprint of a single process was not measured.

- `--max-cached-hist-node 64` caps the cached histograms without changing the model (xgboost >= 2.1);
- `--max-bin 64` cuts memory about four times but changes the model slightly (not the published setting);
- `--device cuda` trains on a GPU (not tested here);
- `--n-jobs N` limits CPU threads.

## What to send back

`work/clf/*_model.pkl`, `work/clf/*_vectorizer.pkl`, `work/clf/metrics.json`, `work/clf/assembly_*.json`
and the console output of the evaluation loop.
