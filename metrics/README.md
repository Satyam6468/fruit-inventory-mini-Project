# metrics/

Accuracy and speed numbers for every model, written by `ml/evaluate.py` (Evaluate page) and
automatically at the end of fine-tuning.

```
metrics/
  summary.csv                         one row per (model, dataset, split) evaluation: easiest file to open in Excel
  <model>/
    eval_<dataset>_<split>.json       precision, recall, mAP50, mAP50-95, per-class numbers, speed, model size
    plots_<dataset>_<split>/          confusion matrix, precision/recall/F1 curves, sample predictions
    training/                         loss and mAP curves from fine-tuning (results.csv, results.png)
```

Only compare models that were scored on the same dataset and split.
