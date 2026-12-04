"""Fine-tune ResNet50 end-to-end on the GPU with strong GPU-side augmentation.
Run:  python train_torch.py   -> models/resnet50_torch.pt, results/torch_*.{json,txt}
"""
import os, glob, json, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageOps
import torchvision
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

ROOT = os.path.dirname(os.path.abspath(__file__))
FOLDERS = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
EPOCHS, BS, LR, SEED = int(os.environ.get("EPOCHS", 14)), 32, 3e-4, 42
dev = "cuda"
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def collect(split):
    p, y = [], []
    for i, f in enumerate(FOLDERS):
        for x in sorted(glob.glob(os.path.join(ROOT, "Dataset", split, f, "*"))):
            p.append(x); y.append(i)
    return p, np.array(y)

def load_all(paths):
    return torch.from_numpy(np.stack([np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB").resize((256, 256), Image.BILINEAR)) for p in paths])).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,256,256

def augment(x):  # x float 0..1, (B,3,256,256) on GPU -> normalised (B,3,224,224)
    B = x.shape[0]; r = lambda lo, hi: torch.empty(B, device=dev).uniform_(lo, hi)
    s = r(0.7, 1.0) * 0.875  # crop fraction of the 256 frame (0.875 == plain centre 224)
    ang = r(-20, 20) * math.pi / 180; flip = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    tx, ty = r(-0.12, 0.12), r(-0.12, 0.12)
    cos, sin = torch.cos(ang) * s, torch.sin(ang) * s
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, (B, 3, 224, 224), align_corners=False), padding_mode="zeros", align_corners=False)
    v = lambda t: t.view(B, 1, 1, 1)
    x = x.clamp(1e-4, 1) ** v(r(0.6, 1.6))                               # gamma
    m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * v(r(0.6, 1.5)) + m + v(r(-0.2, 0.2))  # contrast / brightness
    inv = (torch.rand(B, device=dev) < 0.1).view(B, 1, 1, 1); x = torch.where(inv, 1 - x, x)  # intensity inversion (T1<->T2-like)
    x = x + torch.randn_like(x) * v(r(0, 0.04))                          # noise
    return ((x.clamp(0, 1) - MEAN) / STD)

def prep(x):  # eval: centre-resize 256 -> 224
    return (F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False) - MEAN) / STD

def make_model():
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(2048, 4)); return m

@torch.no_grad()
def predict(model, X, flip=True):
    model.eval(); out = []
    for i in range(0, len(X), 64):
        x = prep(X[i:i + 64].to(dev).float() / 255)
        with torch.autocast("cuda"):
            p = model(x).float().softmax(1)
            if flip: p = (p + model(x.flip(3)).float().softmax(1)) / 2
        out.append(p.cpu())
    return torch.cat(out).numpy()

if __name__ == "__main__":
    np.random.seed(SEED); torch.manual_seed(SEED)
    ptr, ytr = collect("Training"); pte, yte = collect("Testing")
    t0 = time.time(); Xtr, Xte = load_all(ptr), load_all(pte); print("loaded", round(time.time() - t0), "s", flush=True)
    idx = np.random.permutation(len(ytr)); nv = int(0.15 * len(idx)); vi, ti = idx[:nv], idx[nv:]
    Xva, yva, Xt, yt = Xtr[vi], ytr[vi], Xtr[ti], torch.from_numpy(ytr[ti])
    model = make_model().to(dev).to(memory_format=torch.channels_last)
    steps = len(ti) // BS
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(); crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, path = 0, os.path.join(ROOT, "models", "resnet50_torch.pt")
    for ep in range(EPOCHS):
        model.train(); tl, t0 = 0, time.time(); perm = torch.randperm(len(ti))
        for b in range(steps):
            j = perm[b * BS:(b + 1) * BS]
            x = augment(Xt[j].to(dev, non_blocking=True).float() / 255).contiguous(memory_format=torch.channels_last); y = yt[j].to(dev)
            with torch.autocast("cuda"): loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item()
        va = accuracy_score(yva, predict(model, Xva, flip=False).argmax(1))
        print(f"epoch {ep+1}/{EPOCHS} loss {tl/steps:.4f} val_acc {va:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if va >= best: best = va; torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path)); P = predict(model, Xte)
    pred = P.argmax(1); acc = accuracy_score(yte, pred)
    rep = classification_report(yte, pred, target_names=CLASS_NAMES, digits=4); cm = confusion_matrix(yte, pred)
    print("TEST accuracy", acc, "\n", cm, "\n", rep, flush=True)
    open(os.path.join(ROOT, "results", "torch_resnet50_report.txt"), "w").write(f"best val {best:.4f}\ntest acc {acc:.4f}\n{rep}\n{cm}")
    json.dump(dict(accuracy=acc, f1=f1_score(yte, pred, average="macro"), val=best), open(os.path.join(ROOT, "results", "torch_metrics.json"), "w"))
