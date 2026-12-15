# -*- coding: utf-8 -*-
"""
bootstrap_deepface_negative_csv.py

Input: CSV negative/match đã có đủ:
label,person,ref_path,Source_Path,test_path

Output:
- identity_comparison_report.csv
- metrics_summary.csv
- bootstrap_report.txt

Chạy:
python bootstrapDeepface.py --csv csv/frontal/negativeSample/gaussian_L1_negative.csv --video-dir video/frontal/gaussian_L1 --out reports/deepface/frontal/gaussian_L1 --gpu
"""

import os
import argparse

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--video-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, default=0.15)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--model", default="Facenet512")
    p.add_argument("--detector", default="retinaface")
    p.add_argument("--prefix", default="/home/iec/Desktop/yennt/PreprocessingImage/")
    return p.parse_args()

args = parse_args()

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
if not args.gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
else:
    os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from deepface import DeepFace
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

MODEL = args.model
DETECTOR = args.detector


def cos(a, b):
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na == 0 or nb == 0 else float(np.dot(a, b) / (na * nb))


def emb(img, ref=None):
    if img is None:
        return None
    try:
        res = DeepFace.represent(
            img_path=img,
            model_name=MODEL,
            detector_backend=DETECTOR,
            enforce_detection=False,
            align=True,
        )
        if isinstance(res, dict):
            res = [res]
        res = [r for r in res if r.get("embedding") is not None]
        if not res:
            return None

        if ref is None:
            def area(r):
                f = r.get("facial_area", {})
                return f.get("w", 1) * f.get("h", 1)
            best = max(res, key=area)
        else:
            best = max(res, key=lambda r: cos(r["embedding"], ref))

        v = np.asarray(best["embedding"], dtype=np.float32)
        n = np.linalg.norm(v)
        return None if n == 0 else v / n
    except Exception as e:
        print("[DeepFace ERROR]", type(e).__name__, e)
        return None


def video_emb(video_path, ref):
    if not os.path.exists(video_path):
        return None

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None

    start = int(total * 0.25)
    end = int(total * 0.75)
    cand = []

    for i in range(start, end, 5):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            break
        e = emb(frame, ref)
        if e is not None:
            cand.append((cos(e, ref), e))

    cap.release()

    if not cand:
        return None

    cand.sort(key=lambda x: x[0], reverse=True)
    top = [x[1] for x in cand[:3]]
    avg = np.mean(top, axis=0)
    n = np.linalg.norm(avg)
    return None if n == 0 else avg / n


def metrics(y, s, th):
    pred = (np.asarray(s) >= th).astype(int)
    out = {
        "MeanCos": float(np.mean(s)),
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
    }
    try:
        out["AUC"] = roc_auc_score(y, s)
    except Exception:
        out["AUC"] = np.nan
    return out


def ci(x):
    return np.mean(x), np.percentile(x, 2.5), np.percentile(x, 97.5)


os.makedirs(args.out, exist_ok=True)

df = pd.read_csv(args.csv)
df.columns = [c.strip() for c in df.columns]

for c in ["ref_path", "Source_Path", "test_path"]:
    df[c] = df[c].astype(str).str.replace(args.prefix, "", regex=False)

rows = []
for _, r in tqdm(df.iterrows(), total=len(df), desc="Extracting"):
    label = int(r["label"])
    person = r["person"]
    ref_p = r["ref_path"]
    deg_p = r["Source_Path"]
    gt_p = r["test_path"]

    ref_img = cv2.imread(ref_p)
    ref_e = emb(ref_img)
    if ref_e is None:
        continue

    base_e = emb(cv2.imread(deg_p), ref_e)
    gt_e = emb(cv2.imread(gt_p), ref_e)

    video_name = os.path.splitext(os.path.basename(deg_p))[0] + ".mp4"
    wan_e = video_emb(os.path.join(args.video_dir, video_name), ref_e)

    rows.append({
        "Person": person,
        "Label": label,
        "Baseline": cos(base_e, ref_e),
        "Wan2.1": cos(wan_e, ref_e),
        "GroundTruth": cos(gt_e, ref_e),
    })

res = pd.DataFrame(rows)
score_path = os.path.join(args.out, "identity_comparison_report.csv")
res.to_csv(score_path, index=False)

print("\nSaved:", score_path)
print("Rows:", len(res))

y = res["Label"].values
methods = ["Baseline", "Wan2.1", "GroundTruth"]

summary = []
for m in methods:
    mt = metrics(y, res[m].fillna(0).values, args.threshold)
    summary.append({"Method": m, **mt})
    print(m, mt)

pd.DataFrame(summary).to_csv(os.path.join(args.out, "metrics_summary.csv"), index=False)

rng = np.random.default_rng(42)
n = len(res)

f1_base, f1_wan, delta = [], [], []
for _ in tqdm(range(args.iters), desc="Bootstrap"):
    idx = rng.integers(0, n, n)
    yb = y[idx]

    mb = metrics(yb, res["Baseline"].values[idx], args.threshold)["F1"]
    mw = metrics(yb, res["Wan2.1"].values[idx], args.threshold)["F1"]

    f1_base.append(mb)
    f1_wan.append(mw)
    delta.append(mw - mb)

b_mean, b_l, b_h = ci(f1_base)
w_mean, w_l, w_h = ci(f1_wan)
d_mean, d_l, d_h = ci(delta)

report = f"""=== DEEPFACE BOOTSTRAP REPORT ===
Input CSV   : {args.csv}
Rows        : {len(res)}
Threshold   : {args.threshold}
Iterations  : {args.iters}

1. F1 95% CI
- Baseline: {b_mean:.4f} [{b_l:.4f}, {b_h:.4f}]
- Wan2.1  : {w_mean:.4f} [{w_l:.4f}, {w_h:.4f}]

2. Delta F1 Wan2.1 - Baseline
- Mean ΔF1: {d_mean:+.4f}
- 95% CI  : [{d_l:.4f}, {d_h:.4f}]
"""

if d_l > 0:
    report += "\n✅ Wan2.1 significantly better."
elif d_h < 0:
    report += "\n⚠️ Baseline significantly better."
else:
    report += "\nℹ️ No significant difference."

report_path = os.path.join(args.out, "bootstrap_report.txt")
open(report_path, "w", encoding="utf-8").write(report)
print("\n" + report)
print("\nSaved:", report_path)
