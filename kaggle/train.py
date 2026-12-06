"""Food-101 trainer for Kaggle (GPU T4 x2) - FA23-BCS-131.
First run  (no model.pt in the checkpoint dataset): fine-tune ResNet-50 on all of train.txt.
Later runs (model.pt present): load it, train 5 epochs on the new batch + 30,000 random train.txt images.
Never touches the reserved 10%. Outputs: model.pt, metrics.json, classes.txt, test.txt in /kaggle/working."""
import os, sys, json, time, random, glob, csv
from pathlib import Path
import torch, torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image

STUDENT_ID = "FA23-BCS-131"
SEED = 587586488
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20
EPOCHS_FIRST = 15          # raise to 20 if train_minutes comes out < 30, lower if > 80
EPOCHS_RETRAIN = 5
EXTRA_IMAGES = 30000
BS_PER_GPU = 128
WORKERS = 4
MAX_TRAIN_MIN = 80         # safety stop for the first run
OUT = Path("/kaggle/working")
dev = "cuda"

def P(*a): print(*a, flush=True)

# ---------- split (same logic as split.py) ----------
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved

def find(name):
    """Find files called `name` anywhere under /kaggle/input (skips the huge images/ folders)."""
    hits = []
    for dp, dn, fn in os.walk("/kaggle/input"):
        dn[:] = [d for d in dn if d != "images"]
        if name in fn: hits.append(os.path.join(dp, name))
    return hits

def find_root():
    for p in find("classes.txt"):
        meta = Path(p).parent
        if meta.name == "meta" and (meta.parent / "images").is_dir():
            return meta.parent
    P("Nothing found. Contents of /kaggle/input:")
    for dp, dn, fn in os.walk("/kaggle/input"):
        if dp.count("/") <= 5: P("  ", dp, dn[:5])
    sys.exit("Food-101 not found under /kaggle/input - attach dansbecker/food-101 as an input")

# ---------- data ----------
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
tf_train = T.Compose([T.RandomResizedCrop(224, scale=(0.35, 1.0)), T.RandomHorizontalFlip(),
                      T.ToTensor(), T.Normalize(MEAN, STD)])
tf_test = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])

class DS(Dataset):
    def __init__(self, items, root, tf, draft=False):
        self.items, self.root, self.tf, self.draft = items, str(root), tf, draft
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        iid, y = self.items[i]
        img = Image.open(f"{self.root}/images/{iid}.jpg")
        if self.draft: img.draft("RGB", (256, 256))   # faster JPEG decode for training
        return self.tf(img.convert("RGB")), y

def loader(items, root, train, bs):
    ds = DS(items, root, tf_train if train else tf_test, draft=train)
    return DataLoader(ds, batch_size=bs, shuffle=train, num_workers=WORKERS, pin_memory=True,
                      drop_last=train, persistent_workers=True, prefetch_factor=4)

# ---------- model ----------
def build(pretrained):
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    m.fc = nn.Linear(2048, 101)
    return m

def wrap(m):
    m = m.to(dev).to(memory_format=torch.channels_last)
    return nn.DataParallel(m) if torch.cuda.device_count() > 1 else m

def train_epoch(model, ld, opt, sched, scaler, crit):
    model.train(); tot = n = 0
    for x, y in ld:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = crit(model(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if sched: sched.step()
        tot += loss.item() * len(y); n += len(y)
    return tot / n

@torch.no_grad()
def evaluate(model, ld):
    model.eval(); ok = n = 0
    for x, y in ld:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last); y = y.to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(x).argmax(1)
        ok += (p == y).sum().item(); n += len(y)
    return ok / n

def bench(n_gpu, n_train, steps=30):
    """GPU-only throughput on a fixed batch -> extrapolated epoch time (for the report)."""
    m = build(False).to(dev).to(memory_format=torch.channels_last)
    if n_gpu > 1: m = nn.DataParallel(m, device_ids=list(range(n_gpu)))
    bs = BS_PER_GPU * n_gpu
    x = torch.randn(bs, 3, 224, 224, device=dev).to(memory_format=torch.channels_last)
    y = torch.randint(0, 101, (bs,), device=dev)
    opt = torch.optim.SGD(m.parameters(), lr=1e-3, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda"); crit = nn.CrossEntropyLoss()
    for i in range(steps + 5):
        if i == 5: torch.cuda.synchronize(); t = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = crit(m(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    torch.cuda.synchronize(); ips = steps * bs / (time.time() - t)
    del m, opt, x, y; torch.cuda.empty_cache()
    return ips, n_train / ips / 60

# ---------- main ----------
ngpu = torch.cuda.device_count()
P("GPU count:", ngpu)
for i in range(ngpu): P("  GPU", i, torch.cuda.get_device_name(i))

root = find_root(); P("Food-101 root:", root)
classes = sorted(l.strip() for l in open(root / "meta" / "classes.txt") if l.strip())
cidx = {c: i for i, c in enumerate(classes)}
train_ids, test_ids, _ = split(SEED, root, TRAIN_FRAC, TEST_FRAC)
P(f"train={len(train_ids)} test={len(test_ids)}")
(OUT / "classes.txt").write_text("\n".join(classes))
(OUT / "test.txt").write_text("\n".join(test_ids))
test_items = [(i, cidx[i.split("/")[0]]) for i in test_ids]

ckpt = find("model.pt")
retrain = bool(ckpt)
bs = BS_PER_GPU * max(1, ngpu)
crit = nn.CrossEntropyLoss(label_smoothing=0.1)
scaler = torch.amp.GradScaler("cuda")

if not retrain:
    P("MODE: first training run")
    bench_info = {}
    for g in sorted({1, ngpu}):
        ips, ep = bench(g, len(train_ids))
        bench_info[f"{g}_gpu"] = {"img_per_s": round(ips, 1), "epoch_minutes_est": round(ep, 2)}
        P(f"BENCH {g} GPU: {ips:.0f} img/s -> ~{ep:.2f} min/epoch (GPU-only)")
    if ngpu > 1:
        P(f"BENCH speedup 2 GPU vs 1 GPU: {bench_info['1_gpu']['epoch_minutes_est'] / bench_info[f'{ngpu}_gpu']['epoch_minutes_est']:.2f}x")
    json.dump(bench_info, open(OUT / "bench.json", "w"), indent=2)

    model = wrap(build(True))
    ld = loader([(i, cidx[i.split("/")[0]]) for i in train_ids], root, True, bs)
    epochs = EPOCHS_FIRST
    opt = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9, nesterov=True, weight_decay=5e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.03, total_steps=epochs * len(ld), pct_start=0.15)
    batch_name = "none"
else:
    P("MODE: retrain from", ckpt[0])
    sd = torch.load(ckpt[0], map_location="cpu")
    m = build(False); m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
    model = wrap(m)
    lt = find("latest.txt")
    batch_name = open(lt[0]).read().strip()
    csvp = find(f"{batch_name}.csv")
    if not csvp: sys.exit(f"batch file {batch_name}.csv not found")
    rows = list(csv.DictReader(open(csvp[0])))
    batch_items = [(r["image_id"].strip(), cidx[r["label"].strip()]) for r in rows]
    extra = random.sample(train_ids, min(EXTRA_IMAGES, len(train_ids)))
    items = batch_items + [(i, cidx[i.split("/")[0]]) for i in extra]
    random.shuffle(items)
    P(f"batch={batch_name} rows={len(batch_items)} extra={len(extra)} total={len(items)}")
    ld = loader(items, root, True, bs)
    epochs = EPOCHS_RETRAIN
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
    sched = None

t0 = time.time()
for ep in range(epochs):
    te = time.time()
    loss = train_epoch(model, ld, opt, sched, scaler, crit)
    P(f"epoch {ep+1}/{epochs} loss={loss:.4f} time={(time.time()-te)/60:.2f} min (total {(time.time()-t0)/60:.1f})")
    if not retrain and (time.time() - t0) / 60 > MAX_TRAIN_MIN:
        P("time budget hit, stopping early"); break

acc = evaluate(model, loader(test_items, root, False, bs))
mins = (time.time() - t0) / 60
P(f"TEST top-1 accuracy = {acc:.4f}   train_minutes = {mins:.1f}")

core = model.module if isinstance(model, nn.DataParallel) else model
torch.save({k: v.cpu() for k, v in core.state_dict().items()}, OUT / "model.pt")

if retrain:
    old = {}
    mp = find("metrics.json")
    if mp: old = json.load(open(mp[0]))
    gpus, tmin = old.get("gpus", ngpu), old.get("train_minutes", round(mins, 1))
else:
    gpus, tmin = ngpu, round(mins, 1)
metrics = {"accuracy": round(acc, 4), "model_version": "build-0" if not retrain else "pending",
           "trained_on_batch": batch_name, "gpus": gpus, "train_minutes": tmin,
           "student_id": STUDENT_ID}
json.dump(metrics, open(OUT / "metrics.json", "w"))
P("metrics.json:", metrics)