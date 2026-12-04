"""Evaluate each model and the ensemble (with/without flip TTA) on Dataset/Testing."""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))
from engine import *  # noqa
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

TEST = os.path.join(ROOT, "Dataset", "Testing")
folders = ["glioma", "meningioma", "notumor", "pituitary"]
paths, y = [], []
for i, f in enumerate(folders):
    for p in sorted(glob.glob(os.path.join(TEST, f, "*"))):
        paths.append(p); y.append(i)
y = np.array(y)
clf = Classifier()
probs = {n: [] for n in clf.models}; probs_f = {n: [] for n in clf.models}
for k, p in enumerate(paths):
    b = to_batch(load_image(p))
    for n, v in clf.predict_each(b).items(): probs[n].append(v)
    for n, v in clf.predict_each(b[:, :, ::-1, :]).items(): probs_f[n].append(v)
    if k % 200 == 0: print(k, flush=True)
P = {n: np.array(v) for n, v in probs.items()}; PF = {n: np.array(v) for n, v in probs_f.items()}
np.savez(os.path.join(ROOT, "results", "test_probs.npz"), y=y, **{f"p_{n}": P[n] for n in P}, **{f"f_{n}": PF[n] for n in PF})
rows = {}
for n in P:
    rows[n] = accuracy_score(y, P[n].argmax(1)); rows[n+"+flip"] = accuracy_score(y, ((P[n]+PF[n])/2).argmax(1))
ens = np.mean([P[n] for n in P], 0); ensf = np.mean([(P[n]+PF[n])/2 for n in P], 0)
rows["ENSEMBLE"] = accuracy_score(y, ens.argmax(1)); rows["ENSEMBLE+flip"] = accuracy_score(y, ensf.argmax(1))
for k, v in rows.items(): print(f"{k:24s} {v:.4f}")
print(confusion_matrix(y, ensf.argmax(1)))
print(classification_report(y, ensf.argmax(1), target_names=CLASS_NAMES, digits=4))
