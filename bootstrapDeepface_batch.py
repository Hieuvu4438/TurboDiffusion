# -*- coding: utf-8 -*-
"""
bootstrapDeepface_batch.py

Bản mở rộng của bootstrapDeepface.py: hỗ trợ chạy 1 file CSV (như cũ)
HOẶC chạy toàn bộ 1 thư mục CSV, tự suy ra video-dir và out-dir tương ứng
cho từng experiment.

Input mỗi CSV cần có đủ các cột:
label,person,ref_path,Source_Path,test_path

=== Chế độ 1 file (giống bản gốc, không đổi cách dùng) ===
python bootstrapDeepface_batch.py \
    --csv csv/frontal/negativeSample/gaussian_L1_negative.csv \
    --video-dir video/frontal/gaussian_L1 \
    --out reports/deepface/frontal/gaussian_L1 \
    --gpu

=== Chế độ cả thư mục (MỚI) ===
Giả định cấu trúc thư mục dạng:
    csv/{view}/negativeSample/{group}_negative.csv
    video/{view}/{group}/...mp4
    reports/deepface/{view}/{group}/...

python bootstrapDeepface_batch.py \
    --csv csv \
    --video-root video \
    --out-root reports/deepface \
    --recursive \
    --gpu

--csv ở đây là THƯ MỤC GỐC chứa các CSV (mặc định tìm file khớp pattern
"*_negative.csv", có thể đổi bằng --csv-glob). Với mỗi CSV tìm được, script
sẽ suy ra:
    - view  = phần thư mục ngay sau --csv (ví dụ "frontal")
    - group = tên file bỏ hậu tố "_negative.csv" (ví dụ "gaussian_L1")
    - video-dir = --video-root / view / group
    - out       = --out-root / view / group

Nếu cấu trúc thư mục của bạn khác (ví dụ không có "view", hoặc group nằm ở
tên thư mục cha thay vì tên file), sửa hàm `infer_view_and_group()` bên dưới
cho khớp - phần còn lại của pipeline không cần đổi.

Cuối cùng script gộp toàn bộ metrics_summary.csv của mọi experiment thành
1 file: {out-root}/ALL_metrics_summary.csv
"""

import os
import argparse
import traceback
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True,
                    help="Đường dẫn 1 file CSV, HOẶC thư mục gốc chứa nhiều CSV (chế độ batch).")
    p.add_argument("--video-dir", default="",
                    help="[Chế độ 1 file] Thư mục video tương ứng với --csv.")
    p.add_argument("--out", default="",
                    help="[Chế độ 1 file] Thư mục output tương ứng với --csv.")
    p.add_argument("--video-root", default="",
                    help="[Chế độ batch] Thư mục gốc chứa video, tổ chức theo view/group.")
    p.add_argument("--out-root", default="",
                    help="[Chế độ batch] Thư mục gốc để lưu output, tổ chức theo view/group.")
    p.add_argument("--recursive", action="store_true",
                    help="[Chế độ batch] Tìm CSV đệ quy trong --csv.")
    p.add_argument("--csv-glob", default="*_negative.csv",
                    help="[Chế độ batch] Pattern glob để nhận diện CSV hợp lệ (mặc định *_negative.csv).")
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


# ----------------------------------------------------------------------
# Các hàm xử lý embedding / metric (giữ nguyên logic bản gốc)
# ----------------------------------------------------------------------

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


# ----------------------------------------------------------------------
# MỚI: khám phá CSV trong thư mục + suy ra video-dir/out tương ứng
# ----------------------------------------------------------------------

def discover_csvs(csv_root, recursive, pattern):
    root = Path(csv_root)
    files = list(root.rglob(pattern)) if recursive else list(root.glob(pattern))
    return sorted(set(files))


def infer_view_and_group(csv_path, csv_root):
    """
    Giả định cấu trúc: csv_root/{view}/negativeSample/{group}_negative.csv
    -> view  = tên thư mục ngay dưới csv_root
    -> group = tên file, bỏ hậu tố "_negative"

    Sửa hàm này nếu cấu trúc thư mục thật của bạn khác.
    """
    rel = csv_path.relative_to(csv_root)
    parts = rel.parts  # ví dụ: ("frontal", "negativeSample", "gaussian_L1_negative.csv")

    view = parts[0] if len(parts) > 1 else ""

    name = csv_path.stem
    if name.endswith("_negative"):
        group = name[: -len("_negative")]
    else:
        group = name

    return view, group


# ----------------------------------------------------------------------
# Xử lý 1 CSV: trích embedding + tính metric + bootstrap
# (đây là nội dung chính của bản gốc, tách thành hàm để tái sử dụng)
# ----------------------------------------------------------------------

def process_one_csv(csv_path, video_dir, out_dir):
    csv_path = str(csv_path)
    print("\n" + "#" * 90)
    print(f"▶ Processing: {csv_path}")
    print(f"  video-dir : {video_dir}")
    print(f"  out       : {out_dir}")
    print("#" * 90)

    if not os.path.exists(csv_path):
        print(f"⚠️ Bỏ qua vì file không tồn tại: {csv_path}")
        return None
    if os.path.getsize(csv_path) == 0:
        print(f"⚠️ Bỏ qua vì file CSV rỗng 0 bytes: {csv_path}")
        return None

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"⚠️ Bỏ qua vì không đọc được CSV: {csv_path}")
        print(f"   Error: {type(e).__name__}: {e}")
        return None

    if df.empty:
        print(f"⚠️ Bỏ qua vì CSV không có dòng dữ liệu: {csv_path}")
        return None

    df.columns = [c.strip() for c in df.columns]
    needed = ["label", "person", "ref_path", "Source_Path", "test_path"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        print(f"⚠️ Bỏ qua vì thiếu cột: {missing}")
        print(f"   Columns hiện có: {list(df.columns)}")
        return None

    if not os.path.isdir(video_dir):
        print(f"⚠️ Bỏ qua vì không tìm thấy video-dir: {video_dir}")
        return None

    os.makedirs(out_dir, exist_ok=True)

    for c in ["ref_path", "Source_Path", "test_path"]:
        df[c] = df[c].astype(str).str.replace(args.prefix, "", regex=False)

    rows = []
    try:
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
            wan_e = video_emb(os.path.join(video_dir, video_name), ref_e)

            rows.append({
                "Person": person,
                "Label": label,
                "Baseline": cos(base_e, ref_e),
                "Wan2.1": cos(wan_e, ref_e),
                "GroundTruth": cos(gt_e, ref_e),
            })
    except Exception as e:
        print(f"⚠️ Bỏ qua vì lỗi trong lúc trích embedding: {csv_path}")
        print(f"   Error: {type(e).__name__}: {e}")
        traceback.print_exc()
        return None

    res = pd.DataFrame(rows)
    if res.empty:
        print(f"⚠️ Bỏ qua vì không trích được embedding nào (có thể mọi ref_path đều fail detect mặt): {csv_path}")
        return None

    score_path = os.path.join(out_dir, "identity_comparison_report.csv")
    res.to_csv(score_path, index=False)
    print("\nSaved:", score_path)
    print("Rows:", len(res))

    y = res["Label"].values
    if len(np.unique(y)) < 2:
        print("⚠️ Cảnh báo: CSV chỉ có 1 loại Label, AUC có thể là NaN.")

    methods = ["Baseline", "Wan2.1", "GroundTruth"]

    summary = []
    for m in methods:
        mt = metrics(y, res[m].fillna(0).values, args.threshold)
        summary.append({"Experiment": os.path.basename(out_dir), "Method": m, **mt})
        print(m, mt)

    summary_df = pd.DataFrame(summary)
    summary_path = os.path.join(out_dir, "metrics_summary.csv")
    summary_df.to_csv(summary_path, index=False)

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
Input CSV   : {csv_path}
Video dir   : {video_dir}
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

    report_path = os.path.join(out_dir, "bootstrap_report.txt")
    open(report_path, "w", encoding="utf-8").write(report)
    print("\n" + report)
    print("\nSaved:", report_path)

    return summary_df


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

def main():
    csv_input = Path(args.csv)

    if csv_input.is_file():
        # ---- Chế độ 1 file, giống bản gốc ----
        if not args.video_dir or not args.out:
            raise SystemExit("Chế độ 1 file cần --video-dir và --out.")
        process_one_csv(csv_input, args.video_dir, args.out)
        return

    if not csv_input.is_dir():
        raise SystemExit(f"--csv không phải file cũng không phải thư mục hợp lệ: {csv_input}")

    # ---- Chế độ batch: --csv là thư mục ----
    if not args.video_root or not args.out_root:
        raise SystemExit("Chế độ batch (--csv là thư mục) cần --video-root và --out-root.")

    csv_files = discover_csvs(csv_input, args.recursive, args.csv_glob)
    if not csv_files:
        print(f"⚠️ Không tìm thấy CSV nào khớp pattern '{args.csv_glob}' trong {csv_input}")
        return

    print(f"Found {len(csv_files)} CSV file(s):")
    for f in csv_files:
        print(f"  - {f}")

    all_summaries = []
    completed, skipped = [], []

    for f in csv_files:
        view, group = infer_view_and_group(f, csv_input)
        video_dir = os.path.join(args.video_root, view, group) if view else os.path.join(args.video_root, group)
        out_dir = os.path.join(args.out_root, view, group) if view else os.path.join(args.out_root, group)

        summary_df = process_one_csv(f, video_dir, out_dir)
        if summary_df is not None:
            summary_df.insert(0, "View", view)
            all_summaries.append(summary_df)
            completed.append(f"{view}/{group}" if view else group)
        else:
            skipped.append(str(f))

    print("\n" + "★" * 100)
    print("DONE")
    print(f"Completed experiments ({len(completed)}): {completed}")
    print(f"Skipped files ({len(skipped)}):")
    for f in skipped:
        print(f"  - {f}")
    print("★" * 100)

    if all_summaries:
        combined = pd.concat(all_summaries, ignore_index=True)
        os.makedirs(args.out_root, exist_ok=True)
        combined_path = os.path.join(args.out_root, "ALL_metrics_summary.csv")
        combined.to_csv(combined_path, index=False)
        print(f"\n💾 Saved combined summary: {combined_path}")


if __name__ == "__main__":
    main()
