# models/

Every model the project can use lives here.

- `yolo26s-seg.pt`, ... : pretrained base models (downloaded the first time they are used)
- `<name>.pt` + `<name>.json` : models you fine-tuned. They are saved here **automatically** when
  training finishes (Fine-tune page, `python -m ml.train`, or the notebook). The `.json` records what the
  model was trained from, on which dataset, with which classes and settings.

Accuracy numbers for each model are in `../metrics/<name>/`.
