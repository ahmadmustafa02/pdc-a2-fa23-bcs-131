# PDC Assignment 2 - FA23-BCS-131 (Food-101)

Multi-GPU fine-tuning on Kaggle (T4 x2), FastAPI serving in Docker on EC2, Jenkins retraining pipeline.

- `kaggle/train.py` - first run (ResNet-50, all of train.txt) and retrain run (new batch + 30k train images)
- `app/` - FastAPI app: `GET /accuracy`, `POST /predict` (field `image`)
- `Dockerfile` - CPU image; `app/model.pt` and `app/metrics.json` are copied in at build time
- `jenkins_build.sh` - the Execute-shell step of the Jenkins job
- `data/` - batch CSVs (`image_id,label`) that trigger retraining
- `split.py`, `config/FA23-BCS-131.json` - per-student split
