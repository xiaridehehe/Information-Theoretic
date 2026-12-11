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
# Stage 2 relation-aware ablations

The four experiments below accept either a Global ResNet or a Pairwise ResNet
Stage 1 checkpoint. They use the residual classifier and independent sigmoid
cosine view gates from `residual_cosine`.

| Experiment | Prototype distribution | Prototype discrimination |
| --- | --- | --- |
| `baseline` | V1 base distribution | Off |
| `static_relation` | Training-set positive Phi with a learned gate | Off |
| `dynamic_relation` | Static relation modulated by each patient's shared-head probabilities | Off |
| `full` | Patient-adaptive relation | On |

The three relation variants anchor the base means and rank the adjusted
prototypes. They share the same explicit shared-head BCE supervision.
The baseline uses the V1 loss. For a frozen label-free checkpoint, the
downstream shared classifier is trained on cached features in all four
experiments. To use the same fine-tuning policy as the original
`residual_cosine` experiment, pass a YAML override with `freeze_stage1: false`.

Run the eight experiments from PowerShell with a fresh output directory for each run.

```powershell
foreach ($backbone in 'global-resnet', 'pairwise-resnet') {
    foreach ($variant in 'baseline', 'static_relation', 'dynamic_relation', 'full') {
        python train_stage2.py --experiment $variant --stage1-checkpoint "runs/$backbone/best.pt" --output "runs/stage2-${backbone}-${variant}"
    }
}
```

Evaluate an experiment with its saved configuration and the original backbone checkpoint.

```powershell
python train_stage2.py --evaluate runs/stage2-global-resnet-full/best.pt --stage1-checkpoint runs/global-resnet/best.pt --output runs/stage2-global-resnet-full-test
```

| V2 YAML key | Default | Effect |
| --- | --- | --- |
| `relation_enabled` | `true` | Apply the relation-based distribution adjustment |
| `relation_gate_enabled` | `true` | Multiply positive Phi by a learned sigmoid gate |
| `patient_evidence_enabled` | `null` | Follow the experiment preset, or set a boolean override |
| `detach_patient_evidence` | `true` | Stop gradients from the relation through predicted evidence |
| `prototype_discrimination_enabled` | `null` | Follow the experiment preset, or set a boolean override |
| `relation_alpha`, `relation_beta` | `0.1` each | Scale the mean and log-standard-deviation shifts |
| `prototype_margin` | `0.2` | Scale the anchor-dependent discrimination margin |
| `lambda_dis` | `0.1` | Weight prototype discrimination |
| `lambda_base` | `1.0` | Weight explicit shared-head BCE in the three relation variants |

For V1-equivalent outputs and loss within a relation experiment, set
`relation_enabled: false`, `prototype_discrimination_enabled: false`, and
`lambda_base: 0`. With the adjustment enabled, the five training samples use
independent noise per patient and disease. Evaluation uses the adjusted means.
Phi and ridge anchors are fitted on training data once and saved in the
checkpoint. CSV and TensorBoard report Shared AUC, Final AUC, prototype shifts,
and discrimination loss. Per-epoch NPZ files store global Phi and
relation gates in `prototypes_*.npz`, patient relations in
`*_relations.npz`, and view gates in `*_gates.npz`.

Run the fast tensor and gradient checks with `python -m unittest -v test_stage2_v2`.

Add `--fusion shared_concat` to any of the four ablations to feed the shared
feature and the three gated view features directly into the final classifier.
Use separate output directories for the two fusion modes. The default fusion
is `residual`. Evaluation restores the fusion mode from the checkpoint.
The three V2 variants continue to supervise the shared head in concatenation
mode. The V1 concatenation baseline uses the original loss, so a fresh
label-free shared head has no Shared AUC.
