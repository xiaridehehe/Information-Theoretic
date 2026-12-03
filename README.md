# MRNet Stage 1

Train with `python train_stage1.py --data-root D:/dataset/MRNet --output runs/stage1`.
The default metadata workbook is `MRNet_Multilabel_Metadata.xlsx` under the data root.
Use `--metadata` to set a different workbook. The baseline workbook splits, label order,
training augmentation, ImageNet normalization and slice max pooling are retained.
Training starts with ImageNet weights for all six independent encoders.

Use `--config path/to/ablation.yaml` to override values from `stage1.yaml`.
A zero weight skips that term and logs zero for its raw and weighted values.
Setting `lambda_pur: 0` also skips Otsu and background feature extraction.
MI uses exams as samples. The default batch size is 2 and MI terms are zero for a
singleton tail batch. Increase the batch size if memory permits to estimate the
joint distribution from more exams.

The output directory contains `metrics.csv`, `tensorboard/`, `last.pt`, and
`best.pt` when validation Mean AUC is defined. Choose a fresh output directory
for each run. Mean AUC averages the labels with defined AUCs. Feature variance
is computed across exams per channel and then averaged across channels.
Average variance at or below 1e-8 is flagged as near-constant.

Evaluate using `python train_stage1.py --evaluate runs/stage1/best.pt --output runs/stage1_eval`.
To run TensorBoard, use `tensorboard --logdir runs/stage1/tensorboard`.

## Stage 1 without disease labels

Run each experiment in a fresh output directory. The default data root is
`D:/dataset/MRNet`.

```powershell
python train_stage1_disentangle.py --shared-mode global --teacher-model resnet18 --output runs/global-resnet
python train_stage1_disentangle.py --shared-mode global --teacher-model dinov2 --output runs/global-dino
python train_stage1_disentangle.py --shared-mode pairwise --teacher-model resnet18 --output runs/pairwise-resnet
python train_stage1_disentangle.py --shared-mode pairwise --teacher-model dinov2 --output runs/pairwise-dino
```

Use `--config custom.yaml` to override settings from `stage1_disentangle.yaml`.
The CLI teacher and shared-mode options take precedence over YAML. Teachers
use pretrained ImageNet ResNet18 or the official DINOv2 ViT-S/14 backbone
from PyTorch Hub. The initial run may need access to the weight hosts and
GitHub. DINO inputs are resized to the next multiple of 14 when needed.
The teacher sees unaugmented slices with a per-slice Otsu foreground mask
applied at native resolution. Its exam features use the existing slice max
aggregation. The student sees the original slices with the existing training
augmentation. Reference caches are shared across runs with the same teacher,
input size and source files. Use `--cache-dir` to change the cache location.

The best checkpoint minimizes the weighted validation loss on a seeded
holdout from the metadata's train division (`--validation-fraction 0.1`).
Batch metrics go to TensorBoard and epoch summaries go to TensorBoard and
`metrics.csv`. Per-view prediction error averages that view's individual
head MSEs. Epoch feature variance is computed across exams and averaged
across channels.

Three independent linear probes fit on frozen features from the original
training division and report results on the original test division. Shared
uses the global embedding or the concatenated pairwise embeddings. Specific
concatenates the three view-specific embeddings. Fusion concatenates both.
The report includes per-disease AUC, macro Mean AUC over defined diseases,
and Delta AUC (Fusion minus Shared). Results are printed and saved to
`probe_auc.csv`.

Use `--skip-probe` to train with a workbook that has no disease labels.
Run probes later with labeled metadata using
`python train_stage1_disentangle.py --probe-checkpoint runs/global-resnet/best.pt --output runs/global-resnet-probe`.
The existing `train_stage1.py` and `train_stage2.py` experiments continue
to use their original checkpoint format.

## Feature interface

Instantiate `Stage1Model(pretrained=False)` and load `checkpoint["model"]`.
Pass the packed original images and slice counts from `collate_packed_views`
to the model in eval mode. `global_shared` is shaped `[exams, 512]`.
`specific` and `shared` map `ax`, `sag` and `cor` to tensors of that same
shape. `base_logits` and `final_logits` are shaped `[exams, 3]` in Abnormal,
ACL Tear, Meniscus Tear order.
