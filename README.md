# Fruit Inventory — counting, fine-tuning and model testing

## Folder layout

```
fruit-inventory-project/
├── frontend/              React (Vite) dashboard
│   └── src/pages/         Counter, Models & Metrics, Fine-tune, Evaluate
├── backend.py, db.py      FastAPI + SQLite inventory   (uvicorn backend:app)
├── api.py                 REST endpoints used by the React pages (counter, models, datasets, jobs)
├── fruit_counter.py       YOLO + ByteTrack counter (reads class names from the model)
├── ml/                    registry, datasets, train, evaluate (also usable from the command line)
├── models/                ALL models: pretrained + every model you fine-tune (saved here automatically)
├── metrics/               accuracy / speed / per-class metrics, one folder per model + summary.csv
├── datasets/              extracted datasets (YOLO format)
└── runs/                  scratch: raw Ultralytics output and job logs (safe to delete)
```

## Run

```bash
pip install -r requirements.txt
uvicorn backend:app            # terminal 1  (API on http://127.0.0.1:8000)

cd frontend
npm install                    # first time only
npm run dev                    # terminal 2  (dashboard on http://localhost:5173)
```

## Download the pretrained models

```bash
python -m ml.download_models                  # all 10 (segmentation + detection, sizes n/s/m/l/x), roughly 1 GB
python -m ml.download_models --task seg       # only the segmentation models
python -m ml.download_models --sizes n s      # only small sizes
python -m ml.download_models --list           # what is already in models/
```
Files already in `models/` are skipped, so it is safe to re-run after an interrupted download.

## Workflow

1. **Fine-tune** page: upload a YOLO-format dataset zip (data.yaml + images/labels, Roboflow "YOLO" export is fine),
   choose a base model, epochs and image size, press start.
2. When training ends, the model is saved to `models/<name>.pt` (+ `<name>.json` with its settings), the training
   curves to `metrics/<name>/training/`, and it is evaluated on `val` (and `test` if present) into `metrics/<name>/`.
3. **Evaluate** page: upload a separate test set and score any models you choose on it. Use the same dataset and split
   for every model you want to compare.
4. **Models & Metrics** page: table + charts of precision, recall, mAP, speed, model size; per-class table,
   confusion matrix, PR curves, training curves. `metrics/summary.csv` opens in Excel.
5. **Counter** page: pick any model from `models/`. New fruit classes are added to the inventory automatically (count 0).

Same thing without the dashboard:

```bash
python -m ml.train    --data datasets/mango/data.yaml --base yolo26s-seg.pt --name mango_s --epochs 50
python -m ml.evaluate --models mango_s mango_m --data datasets/mango_test/data.yaml --split test
python fruit_counter.py --source webcam --model mango_s
```

## Notes

- Models can only be scored on a dataset with the **same classes in the same order**. COCO-pretrained models cannot be
  scored on custom fruit classes; fine-tune them first.
- mAP is measured per image. For inventory, also check count error on real conveyor videos.
- Training needs `ultralytics` and ideally an NVIDIA GPU, on the machine running the dashboard.
- Dataset zips are streamed to disk by the backend, so large uploads work; there is no fixed size limit.
- The backend allows requests from `http://localhost:5173` (CORS in `backend.py`). If you serve the frontend elsewhere, add that origin there.
- The API address is set in `frontend/src/api.js` (`BASE_URL`).
- `fineTuning.ipynb` (empty) was removed; `fine_tune_fruit_models.ipynb` has a new last section that saves its models into `models/`.
