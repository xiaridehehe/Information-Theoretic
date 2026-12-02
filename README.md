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

## Feature interface

Instantiate `Stage1Model(pretrained=False)` and load `checkpoint["model"]`.
Pass the packed original images and slice counts from `collate_packed_views`
to the model in eval mode. `global_shared` is shaped `[exams, 512]`.
`specific` and `shared` map `ax`, `sag` and `cor` to tensors of that same
shape. `base_logits` and `final_logits` are shaped `[exams, 3]` in Abnormal,
ACL Tear, Meniscus Tear order.
