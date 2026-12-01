# Detector fine-tuning on a server

DocLayout-YOLO (vendored fork in `perestruct/DocLayout`, required: the pip package builds a different head)
fine-tuned from the pre-trained checkpoint on the 87 training pages of split; 10 classes.
The package contains all 110 pages in YOLO format, including the 17 unreleased ones - keep it private.

```bash
tar xf perestruct_detector.tar && cd perestruct_detector
pip install torch torchvision pyyaml opencv-python-headless pillow tqdm matplotlib pandas seaborn scipy psutil py-cpuinfo huggingface_hub thop
python experiments/detector/finetune_detector.py --device 0
python experiments/detector/eval_detector.py --split test --device 0 finetuned=work/detector_runs/seed0/weights/best.pt
```

Result: `work/detector_runs/seed0/weights/best.pt` and `results.csv`.
The detector currently used by the pipeline (`perestruct/model/layout_detector.pt`) was trained with this
script locally on MPS; rerun only if the training set changes.
The dependency list above is the usual ultralytics set and was not verified on a clean machine.
