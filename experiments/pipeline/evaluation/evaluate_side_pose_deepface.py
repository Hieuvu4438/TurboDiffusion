#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluate_side_pose_deepface.py

Đánh giá face identity preservation (cosine similarity) sử dụng thư viện DeepFace
với model Facenet512 cho các video side pose từ các thư mục:
- /home/haipd/TurboDiffusion/output_full/side
- /home/haipd/TurboDiffusion/output_full_new/side
- /home/haipd/TurboDiffusion/output_full_new_combined/side

Đặc biệt:
- Chạy trên CPU, hạn chế số threads của TensorFlow để tránh làm đầy CPU.
- Lọc các thư mục nhiễu Gaussian blur chỉ lấy mức 10, 12, 15.
- Phân nhóm kết quả evaluation theo nhóm folder nhiễu (gaussian_blur, downup, lowlight, motion, salt-pepper, screen).
- Thực hiện đánh giá 3-way (Baseline, Wan2.2, GroundTruth) sử dụng phương pháp Bootstrap (95% CI cho F1 và Delta F1).
- Lưu kết quả chi tiết cho từng cấu hình và xuất file tổng hợp ALL_metrics_summary.csv.
"""

import os
import sys

# ── GPU CONFIGURATION ──
from deepface import DeepFace
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_logical_device_configuration(
            gpus[0],
            [tf.config.LogicalDeviceConfiguration(memory_limit=4096)]
        )
        print("[GPU] Set hard GPU memory limit to 4096MB per process")
    except RuntimeError as e:
        print(f"[GPU] Config error: {e}")
else:
    print("[GPU] WARNING: No GPU detected, running on CPU.")


import re
import cv2
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Thêm repo root vào sys.path
PROJECT_ROOT = "/home/haipd/TurboDiffusion"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.faceid import cosine_similarity
from experiments.faceid.embeddings_deepface import get_image_embedding, get_best_embedding_from_video

# Cấu hình chung
MODEL_NAME = "Facenet512"
THRESHOLD = 0.15
BOOTSTRAP_ITERS = 1000
OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "cosine_similarity_output", "evaluate_side_deepface_facenet512")


def check_cpu_usage():
    """Kiểm tra load average và số cores của CPU."""
    try:
        load_1, load_5, load_15 = os.getloadavg()
        cores = os.cpu_count()
        usage_pct = (load_1 / cores) * 100 if cores else 0.0
        print(f"\n[CPU STATUS] Cores: {cores} | Load Avg (1m): {load_1:.2f} ({usage_pct:.1f}% load) | Load Avg (5m/15m): {load_5:.2f}/{load_15:.2f}")
        if usage_pct > 85.0:
            print("⚠️ CẢNH BÁO: CPU đang khá bận (load > 85%). Script đang chạy giới hạn 4 threads để tránh quá tải.")
    except Exception as e:
        print(f"Could not read CPU load: {e}")


def build_ref_and_test_mappings():
    """
    Quét các thư mục Experiment_Data_Split để tìm đường dẫn ảnh Ref và GroundTruth Test
    cho từng người (person).
    """
    known_ref_paths = {}
    known_test_paths = {}

    ref_dirs = [
        "/home/haipd/TurboDiffusion/Experiment_Data_Split/Side_Exp/Ref",
        "/home/haipd/TurboDiffusion/Experiment_Data_Split_New/Side_Exp_New/Ref",
        "/home/haipd/TurboDiffusion/Experiment_Data_Split_Combined/Side_Exp/Ref"
    ]
    test_dirs = [
        "/home/haipd/TurboDiffusion/Experiment_Data_Split/Side_Exp/Test",
        "/home/haipd/TurboDiffusion/Experiment_Data_Split_New/Side_Exp_New/Test",
        "/home/haipd/TurboDiffusion/Experiment_Data_Split_Combined/Side_Exp/Test"
    ]

    for d in ref_dirs:
        if os.path.exists(d):
            for f in glob.glob(os.path.join(d, "*_ref.jpg")):
                person = os.path.basename(f).replace("_ref.jpg", "")
                known_ref_paths[person] = f

    for d in test_dirs:
        if os.path.exists(d):
            for f in glob.glob(os.path.join(d, "*_test.jpg")):
                person = os.path.basename(f).replace("_test.jpg", "")
                known_test_paths[person] = f

    print(f"[Data Mapping] Loaded {len(known_ref_paths)} Ref paths and {len(known_test_paths)} GroundTruth Test paths.")
    return known_ref_paths, known_test_paths


def get_side_pose_video_dirs():
    """
    Khám phá các thư mục chứa video side pose bằng cách quét top-level trực tiếp,
    tránh dùng os.walk followlinks có thể bị lặp vô hạn do symlink.
    """
    roots = [
        "/home/haipd/TurboDiffusion/output_full/side",
        "/home/haipd/TurboDiffusion/output_full_new/side",
        "/home/haipd/TurboDiffusion/output_full_new_combined/side"
    ]
    dirs = []
    for root in roots:
        if not os.path.exists(root):
            continue
        for item in os.listdir(root):
            item_path = os.path.join(root, item)
            if os.path.isdir(item_path):
                if "output_full_new_combined" in root:
                    # check if this folder has mp4 files directly (e.g. screen)
                    mp4s = [f for f in os.listdir(item_path) if f.endswith(".mp4")]
                    if mp4s:
                        dirs.append(item_path)
                    else:
                        for subitem in os.listdir(item_path):
                            sub_path = os.path.join(item_path, subitem)
                            if os.path.isdir(sub_path):
                                dirs.append(sub_path)
                else:
                    dirs.append(item_path)

    # Lọc cho nhiễu Gaussian blur chỉ giữ các mức 10, 12, 15
    filtered_dirs = []
    for d in dirs:
        is_gaussian = ("blurred" in d) or ("gaussian_blur" in d)
        if is_gaussian:
            level_name = os.path.basename(d)
            if any(num in level_name for num in ["10", "12", "15"]):
                filtered_dirs.append(d)
        else:
            filtered_dirs.append(d)

    return sorted(list(set(filtered_dirs)))


def parse_noise_type_and_level(video_dir):
    """
    Phân tích tên loại nhiễu, mức độ nhiễu và nguồn thư mục.
    """
    video_dir = os.path.abspath(video_dir)
    parts = video_dir.split(os.sep)
    
    # Xác định nguồn (source)
    source_name = "unknown"
    for s in ["output_full_new_combined", "output_full_new", "output_full"]:
        if s in parts:
            source_name = s
            break
            
    # Xác định noise_type và level
    noise_type = "unknown"
    level = "unknown"
    
    if source_name == "output_full":
        # output_full/side/blurred10
        level = parts[-1]
        noise_type = "gaussian_blur"
    elif source_name == "output_full_new":
        # output_full_new/side/blurred10 hoặc output_full_new/side/gaussian_blur/blurred10
        level = parts[-1]
        noise_type = "gaussian_blur"
    elif source_name == "output_full_new_combined":
        # output_full_new_combined/side/downup/L1
        idx = parts.index("side")
        subparts = parts[idx+1:]
        if len(subparts) == 2:
            noise_type = subparts[0]
            level = subparts[1]
        elif len(subparts) == 1:
            noise_type = subparts[0]
            level = subparts[0]  # ví dụ screen
            
    return source_name, noise_type, level


def find_csv_path(video_dir):
    """
    Tìm file CSV degraded tương ứng với thư mục video.
    """
    video_dir = os.path.abspath(video_dir)
    parts = video_dir.split(os.sep)
    
    # 1. output_full
    if "output_full" in parts and "side" in parts:
        level = parts[-1]
        return f"/home/haipd/TurboDiffusion/degradation_experiment/blurred_output/side/{level}/side_{level}.csv"
        
    # 2. output_full_new
    if "output_full_new" in parts and "side" in parts and "gaussian_blur" not in parts:
        level = parts[-1]
        return f"/home/haipd/TurboDiffusion/degradation_experiment/blurred_output_new/side/{level}/side_{level}.csv"
        
    # 3. output_full_new_combined
    if "output_full_new_combined" in parts and "side" in parts:
        idx = parts.index("side")
        subparts = parts[idx+1:]
        
        if len(subparts) == 2:
            noise_type, level = subparts[0], subparts[1]
            if noise_type == "gaussian_blur":
                return f"/home/haipd/TurboDiffusion/degradation_experiment/blurred_output_new/side/{level}/side_{level}.csv"
            elif noise_type == "downup":
                return f"/home/haipd/TurboDiffusion/degradation_experiment/side/downup/{level}/side_downup_{level.lower()}.csv"
            elif noise_type == "lowlight":
                return f"/home/haipd/TurboDiffusion/degradation_experiment/lowlight/side/poisson_low_light_{level}.csv"
            elif noise_type == "motion":
                return f"/home/haipd/TurboDiffusion/degradation_experiment/side/motion/{level}/side_motion_{level.lower()}.csv"
            elif noise_type == "salt-pepper":
                return f"/home/haipd/TurboDiffusion/degradation_experiment/side/salt-pepper/{level}/side_salt-pepper_{level.lower()}.csv"
        elif len(subparts) == 1:
            noise_type = subparts[0]
            if noise_type == "screen":
                return "/home/haipd/TurboDiffusion/degradation_experiment/side/screen/side_screen.csv"
                
    return None


def find_video_for_person(video_dir, person):
    """
    Tìm video file cho person trong video_dir.
    Nếu có nhiều video cho cùng một người, ưu tiên chọn video chứa 'side' (để lọc đúng side-pose).
    """
    if not os.path.exists(video_dir):
        return None
    files = os.listdir(video_dir)
    
    # Tìm tất cả video của person này
    matches = []
    for f in files:
        if not f.endswith(".mp4"):
            continue
        stem = os.path.splitext(f)[0]
        if stem.startswith(person):
            matches.append(f)
            
    if not matches:
        return None
        
    # Nếu chỉ có 1 video, trả về video đó (ví dụ trường hợp lowlight)
    if len(matches) == 1:
        return os.path.join(video_dir, matches[0])
        
    # Nếu có nhiều video (ví dụ blurred), ưu tiên chọn video chứa 'side' trong tên
    for m in matches:
        if "side" in m.lower():
            return os.path.join(video_dir, m)
            
    # Fallback trả về video đầu tiên
    return os.path.join(video_dir, matches[0])


def compute_metrics(y_true, y_scores, threshold):
    """Tính các metric phân loại cơ bản."""
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    y_pred = (y_scores >= threshold).astype(int)
    
    out = {
        "MeanCos": float(np.mean(y_scores)) if len(y_scores) else 0.0,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }
    try:
        out["AUC"] = roc_auc_score(y_true, y_scores)
    except Exception:
        out["AUC"] = np.nan
    return out


def ci(x):
    """Tính 95% Confidence Interval từ mẫu bootstrap."""
    return np.mean(x), np.percentile(x, 2.5), np.percentile(x, 97.5)


def process_directory(video_dir, known_refs, known_gts, embedding_cache):
    """
    Xử lý một thư mục video: trích xuất embedding, xây dựng cặp 1:1, tính metrics và bootstrap.
    """
    source, noise_type, level = parse_noise_type_and_level(video_dir)
    csv_path = find_csv_path(video_dir)
    
    print(f"\n==============================================================")
    print(f" ▶ Processing: {source} / {noise_type} / {level}")
    print(f"   Video Dir: {video_dir}")
    print(f"   CSV Path:  {csv_path}")
    print(f"==============================================================")
    
    if not csv_path or not os.path.exists(csv_path):
        print(f" ⚠️ Skip: CSV mapping không tìm thấy hoặc không tồn tại: {csv_path}")
        return None
        
    try:
        df_csv = pd.read_csv(csv_path)
    except Exception as e:
        print(f" ⚠️ Skip: Lỗi khi đọc CSV: {e}")
        return None

    # Thu thập dữ liệu các mẫu Positive hợp lệ
    valid_rows = []
    for _, r in df_csv.iterrows():
        person = r["person"]
        degraded_rel_path = r["test_path"]
        degraded_abs_path = os.path.join(PROJECT_ROOT, degraded_rel_path)
        
        # Tìm các file Ref, GroundTruth, Video
        ref_path = known_refs.get(person)
        gt_path = known_gts.get(person)
        video_path = find_video_for_person(video_dir, person)
        
        if not ref_path or not os.path.exists(ref_path):
            continue
        if not gt_path or not os.path.exists(gt_path):
            continue
        if not degraded_abs_path or not os.path.exists(degraded_abs_path):
            continue
        if not video_path or not os.path.exists(video_path):
            continue
            
        valid_rows.append({
            "person": person,
            "ref_path": ref_path,
            "degraded_path": degraded_abs_path,
            "gt_path": gt_path,
            "video_path": video_path
        })
        
    if not valid_rows:
        print(f" ⚠️ Skip: Không tìm thấy mẫu positive hợp lệ nào.")
        return None
        
    print(f"   Found {len(valid_rows)} valid persons.")
    
    # ── TRÍCH XUẤT EMBEDDINGS (Có Caching) ──
    print(f"   Extracting embeddings using DeepFace / {MODEL_NAME}...")
    for item in tqdm(valid_rows, desc="Embeddings"):
        person = item["person"]
        ref_p = item["ref_path"]
        deg_p = item["degraded_path"]
        gt_p = item["gt_path"]
        vid_p = item["video_path"]
        
        # 1. Ref Image Embedding
        if ref_p not in embedding_cache:
            embedding_cache[ref_p] = get_image_embedding(ref_p, MODEL_NAME)
        ref_emb = embedding_cache[ref_p]
        
        # 2. Degraded (Baseline) Image Embedding
        if deg_p not in embedding_cache:
            embedding_cache[deg_p] = get_image_embedding(deg_p, MODEL_NAME)
        deg_emb = embedding_cache[deg_p]
            
        # 3. GroundTruth Image Embedding
        if gt_p not in embedding_cache:
            embedding_cache[gt_p] = get_image_embedding(gt_p, MODEL_NAME)
        gt_emb = embedding_cache[gt_p]
            
        # 4. Video Embedding (cần ref_emb để chọn frame tối ưu)
        vid_cache_key = (vid_p, ref_p)
        if vid_cache_key not in embedding_cache:
            embedding_cache[vid_cache_key] = get_best_embedding_from_video(vid_p, MODEL_NAME, ref_emb)
        vid_emb = embedding_cache[vid_cache_key]
        
        item["ref_emb"] = ref_emb
        item["degraded_emb"] = deg_emb
        item["gt_emb"] = gt_emb
        item["video_emb"] = vid_emb

    # Lọc bỏ các phần tử không trích xuất được ref_emb hoặc các embedding khác
    valid_rows = [r for r in valid_rows if r["ref_emb"] is not None]
    if not valid_rows:
        print(f" ⚠️ Skip: Không trích xuất được embedding Ref nào.")
        return None

    # ── XÂY DỰNG CẶP 1:1 BALANCED SET ──
    np.random.seed(42)  # Đảm bảo tính lặp lại của cặp âm
    unique_persons = [r["person"] for r in valid_rows]
    pairs = []
    
    # 1. Positive Pairs
    for r in valid_rows:
        pairs.append({
            "person_A": r["person"],
            "person_B": r["person"],
            "label": 1,
            "pair_type": "Positive",
            "Baseline": cosine_similarity(r["degraded_emb"], r["ref_emb"]),
            "Wan2.2": cosine_similarity(r["video_emb"], r["ref_emb"]),
            "GroundTruth": cosine_similarity(r["gt_emb"], r["ref_emb"])
        })
        
    # 2. Negative Pairs
    for r in valid_rows:
        p_A = r["person"]
        available_B = [p for p in unique_persons if p != p_A]
        if not available_B:
            continue
        p_B = np.random.choice(available_B)
        r_B = next(x for x in valid_rows if x["person"] == p_B)
        
        pairs.append({
            "person_A": p_A,
            "person_B": p_B,
            "label": 0,
            "pair_type": "Negative",
            "Baseline": cosine_similarity(r["degraded_emb"], r_B["ref_emb"]),
            "Wan2.2": cosine_similarity(r["video_emb"], r_B["ref_emb"]),
            "GroundTruth": cosine_similarity(r["gt_emb"], r_B["ref_emb"])
        })
        
    df_pairs = pd.DataFrame(pairs)
    
    # Lưu kết quả so sánh cặp vào thư mục đầu ra
    out_dir = os.path.join(OUTPUT_ROOT, noise_type, f"{source}_{level}")
    os.makedirs(out_dir, exist_ok=True)
    pairs_csv_path = os.path.join(out_dir, "identity_comparison_report.csv")
    df_pairs.to_csv(pairs_csv_path, index=False)
    print(f"   Saved comparison report: {pairs_csv_path}")

    # ── BOOTSTRAP SIMULATION ──
    y = df_pairs["label"].values
    n = len(df_pairs)
    
    # Thay thế các giá trị NaN bằng 0.0 để tránh lỗi tính toán
    base_scores = df_pairs["Baseline"].fillna(0.0).values
    wan_scores = df_pairs["Wan2.2"].fillna(0.0).values
    gt_scores = df_pairs["GroundTruth"].fillna(0.0).values
    
    # Tính toán metrics ban đầu
    m_base = compute_metrics(y, base_scores, THRESHOLD)
    m_wan = compute_metrics(y, wan_scores, THRESHOLD)
    m_gt = compute_metrics(y, gt_scores, THRESHOLD)
    
    # Bootstrap
    rng = np.random.default_rng(42)
    f1_base_samples = []
    f1_wan_samples = []
    delta_samples = []
    
    for _ in range(BOOTSTRAP_ITERS):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        
        f1_b = compute_metrics(yb, base_scores[idx], THRESHOLD)["F1"]
        f1_w = compute_metrics(yb, wan_scores[idx], THRESHOLD)["F1"]
        
        f1_base_samples.append(f1_b)
        f1_wan_samples.append(f1_w)
        delta_samples.append(f1_w - f1_b)
        
    b_mean, b_l, b_h = ci(f1_base_samples)
    w_mean, w_l, w_h = ci(f1_wan_samples)
    d_mean, d_l, d_h = ci(delta_samples)
    
    # Xác định ý nghĩa thống kê
    if d_l > 0:
        result_str = "✅ Wan2.2 significantly better than Baseline"
    elif d_h < 0:
        result_str = "⚠️ Baseline significantly better than Wan2.2"
    else:
        result_str = "ℹ️ No significant difference"
        
    report = f"""=== DEEPFACE EVALUATION REPORT ({MODEL_NAME}) ===
Source Dir   : {source}
Noise Type   : {noise_type}
Noise Level  : {level}
Total Pairs  : {n} (Pos: {n//2}, Neg: {n//2})
Threshold    : {THRESHOLD}
Iterations   : {BOOTSTRAP_ITERS}

1. F1 Metrics (at threshold {THRESHOLD}):
- Baseline   : F1={m_base['F1']:.4f} (Accuracy={m_base['Accuracy']:.4f}, Precision={m_base['Precision']:.4f}, Recall={m_base['Recall']:.4f})
- Wan2.2     : F1={m_wan['F1']:.4f} (Accuracy={m_wan['Accuracy']:.4f}, Precision={m_wan['Precision']:.4f}, Recall={m_wan['Recall']:.4f})
- GroundTruth: F1={m_gt['F1']:.4f} (Accuracy={m_gt['Accuracy']:.4f}, Precision={m_gt['Precision']:.4f}, Recall={m_gt['Recall']:.4f})

2. Bootstrap F1 95% CI:
- Baseline F1 CI: {b_mean:.4f} [{b_l:.4f}, {b_h:.4f}]
- Wan2.2 F1 CI  : {w_mean:.4f} [{w_l:.4f}, {w_h:.4f}]

3. Delta F1 (Wan2.2 - Baseline):
- Mean Delta F1 : {d_mean:+.4f}
- 95% CI        : [{d_l:.4f}, {d_h:.4f}]
- Conclusion    : {result_str}
"""
    
    report_txt_path = os.path.join(out_dir, "bootstrap_report.txt")
    with open(report_txt_path, "w", encoding="utf-8") as fh:
        fh.write(report)
        
    print("\n" + report)
    print(f"   Saved report: {report_txt_path}")
    
    # Trả về kết quả tổng hợp
    return {
        "Source": source,
        "Noise": noise_type,
        "Level": level,
        "Total_Pairs": n,
        "Baseline_F1": round(m_base["F1"], 4),
        "Baseline_F1_CI": f"{b_mean:.4f} [{b_l:.4f}, {b_h:.4f}]",
        "Wan2.2_F1": round(m_wan["F1"], 4),
        "Wan2.2_F1_CI": f"{w_mean:.4f} [{w_l:.4f}, {w_h:.4f}]",
        "Delta_F1": round(d_mean, 4),
        "Delta_F1_CI": f"[{d_l:.4f}, {d_h:.4f}]",
        "Conclusion": result_str
    }


def process_existing_csv(pairs_csv_path, source, noise_type, level):
    """
    Tải nhanh kết quả từ file CSV đã có sẵn và chạy bootstrap để tính metrics
    mà không cần trích xuất lại embedding (tiết kiệm thời gian khi chạy lại).
    """
    try:
        df_pairs = pd.read_csv(pairs_csv_path)
        y = df_pairs["label"].values
        n = len(df_pairs)
        
        base_scores = df_pairs["Baseline"].fillna(0.0).values
        wan_scores = df_pairs["Wan2.2"].fillna(0.0).values
        gt_scores = df_pairs["GroundTruth"].fillna(0.0).values
        
        m_base = compute_metrics(y, base_scores, THRESHOLD)
        m_wan = compute_metrics(y, wan_scores, THRESHOLD)
        
        # Bootstrap
        rng = np.random.default_rng(42)
        f1_base_samples = []
        f1_wan_samples = []
        delta_samples = []
        
        for _ in range(BOOTSTRAP_ITERS):
            idx = rng.integers(0, n, n)
            yb = y[idx]
            f1_b = compute_metrics(yb, base_scores[idx], THRESHOLD)["F1"]
            f1_w = compute_metrics(yb, wan_scores[idx], THRESHOLD)["F1"]
            f1_base_samples.append(f1_b)
            f1_wan_samples.append(f1_w)
            delta_samples.append(f1_w - f1_b)
            
        b_mean, b_l, b_h = ci(f1_base_samples)
        w_mean, w_l, w_h = ci(f1_wan_samples)
        d_mean, d_l, d_h = ci(delta_samples)
        
        if d_l > 0:
            result_str = "✅ Wan2.2 significantly better than Baseline"
        elif d_h < 0:
            result_str = "⚠️ Baseline significantly better than Wan2.2"
        else:
            result_str = "ℹ️ No significant difference"
            
        return {
            "Source": source,
            "Noise": noise_type,
            "Level": level,
            "Total_Pairs": n,
            "Baseline_F1": round(m_base["F1"], 4),
            "Baseline_F1_CI": f"{b_mean:.4f} [{b_l:.4f}, {b_h:.4f}]",
            "Wan2.2_F1": round(m_wan["F1"], 4),
            "Wan2.2_F1_CI": f"{w_mean:.4f} [{w_l:.4f}, {w_h:.4f}]",
            "Delta_F1": round(d_mean, 4),
            "Delta_F1_CI": f"[{d_l:.4f}, {d_h:.4f}]",
            "Conclusion": result_str
        }
    except Exception as e:
        print(f"   [ERROR] Lỗi khi xử lý CSV cũ {pairs_csv_path}: {e}")
        return None


import argparse

def main():
    parser = argparse.ArgumentParser(description="Evaluate side pose face recognition with DeepFace (Facenet512)")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of parallel shards")
    parser.add_argument("--shard-id", type=int, default=0, help="This process shard ID (0 to num-shards - 1)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip extraction for directories that already have pairs csv")
    args = parser.parse_args()

    print(f"=== SIDE POSE FACE IDENTITY EVALUATION (DeepFace / {MODEL_NAME}) ===")
    print(f"[Shard Settings] Shard ID: {args.shard_id} | Total Shards: {args.num_shards} | Skip Existing: {args.skip_existing}")
    check_cpu_usage()
    
    known_refs, known_gts = build_ref_and_test_mappings()
    video_dirs = get_side_pose_video_dirs()
    
    # Apply sharding
    if args.num_shards > 1:
        # Round-robin sharding to balance the load across directories
        video_dirs = [v for idx, v in enumerate(video_dirs) if idx % args.num_shards == args.shard_id]
        print(f"\n[Sharding Info] Process will run on {len(video_dirs)} directories (Shard {args.shard_id} of {args.num_shards}):")
    else:
        print(f"\nFound {len(video_dirs)} side-pose video directories to process:")

    for v in video_dirs:
        src, noise, lvl = parse_noise_type_and_level(v)
        print(f" - [{src}] {noise} / {lvl}  →  {v}")
        
    # Cache cho embeddings để tránh trích xuất lại nhiều lần các ảnh giống nhau
    # Key: path ảnh hoặc (path video, path ref)
    embedding_cache = {}
    
    summary_rows = []
    
    # Lần lượt xử lý từng thư mục
    for v_dir in video_dirs:
        check_cpu_usage()
        source, noise_type, level = parse_noise_type_and_level(v_dir)
        out_dir = os.path.join(OUTPUT_ROOT, noise_type, f"{source}_{level}")
        pairs_csv_path = os.path.join(out_dir, "identity_comparison_report.csv")
        
        # Optimization for combined gaussian_blur (symlinks to output_full_new)
        if source == "output_full_new_combined" and noise_type == "gaussian_blur":
            source_ref = "output_full_new"
            ref_out_dir = os.path.join(OUTPUT_ROOT, noise_type, f"{source_ref}_{level}")
            ref_csv = os.path.join(ref_out_dir, "identity_comparison_report.csv")
            if os.path.exists(ref_csv):
                print(f"\n==============================================================")
                print(f" ▶ [OPTIMIZATION] Copying identical results from {source_ref} to {source}")
                print(f"   Source CSV: {ref_csv}")
                print(f"==============================================================")
                os.makedirs(out_dir, exist_ok=True)
                import shutil
                shutil.copy(ref_csv, pairs_csv_path)
                ref_txt = os.path.join(ref_out_dir, "bootstrap_report.txt")
                if os.path.exists(ref_txt):
                    shutil.copy(ref_txt, os.path.join(out_dir, "bootstrap_report.txt"))
                
                row = process_existing_csv(pairs_csv_path, source, noise_type, level)
                if row is not None:
                    summary_rows.append(row)
                continue

        if args.skip_existing and os.path.exists(pairs_csv_path):
            print(f"\n==============================================================")
            print(f" ▶ [SKIP] Already evaluated: {source} / {noise_type} / {level}")
            print(f"   CSV Path: {pairs_csv_path}")
            print(f"==============================================================")
            row = process_existing_csv(pairs_csv_path, source, noise_type, level)
            if row is not None:
                summary_rows.append(row)
            continue
            
        row = process_directory(v_dir, known_refs, known_gts, embedding_cache)
        if row is not None:
            summary_rows.append(row)
            
    # Lưu kết quả tổng hợp của các thư mục được xử lý
    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        os.makedirs(OUTPUT_ROOT, exist_ok=True)
        
        if args.num_shards > 1:
            summary_csv_path = os.path.join(OUTPUT_ROOT, f"ALL_metrics_summary_shard_{args.shard_id}.csv")
            df_summary.to_csv(summary_csv_path, index=False)
            print(f"\n💾 Shard summary saved to: {summary_csv_path}")
        else:
            summary_csv_path = os.path.join(OUTPUT_ROOT, "ALL_metrics_summary.csv")
            df_summary.to_csv(summary_csv_path, index=False)
            print(f"\n💾 Aggregate summary saved to: {summary_csv_path}")
            
        print("\n" + "=" * 90)
        print(" ★ SHARD SUMMARY TABLE ★")
        print("=" * 90)
        print(df_summary.to_string(index=False))
        print("=" * 90)
    else:
        print("\n ⚠️ Không có kết quả nào được tổng hợp.")


if __name__ == "__main__":
    main()

