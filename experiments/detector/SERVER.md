# Fine-tuning the layout detector

DocLayout-YOLO is fine-tuned on the training pages of the benchmark with the fork in `perestruct/DocLayout`; the pip package
builds a different detection head. Hyper-parameters are in `finetune_args.yaml`.

Input:

- the benchmark pages in YOLO format in `work/yolo_prep/yolo/`: `images/<page>.jpg`, `labels/<page>.txt` and `dataset.yaml`
  with the class names;
- a checkpoint to start from (`--pretrained`). The released detector started from DocLayout-YOLO adapted on 1,426 newspaper
  pages; that intermediate checkpoint is not included. The 599 public pages of this corpus are on
  [Zenodo](https://zenodo.org/records/20607645).

```bash
pip install torch torchvision pyyaml opencv-python-headless pillow tqdm matplotlib pandas seaborn scipy psutil py-cpuinfo huggingface_hub thop
python experiments/detector/finetune_detector.py --pretrained best.pt --device 0
python experiments/detector/eval_detector.py --split test --device 0 finetuned=work/detector_runs/seed0/weights/best.pt
```

The weights are written to `work/detector_runs/seed0/weights/best.pt`. The detector used by the system is
`perestruct/model/layout_detector.pt`.
