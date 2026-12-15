import os
import sys
import shutil
import numpy as np
import pandas as pd

PROJECT_ROOT = "/home/haipd/TurboDiffusion"
sys.path.insert(0, PROJECT_ROOT)

from experiments.pipeline.evaluation.evaluate_side_pose_deepface import compute_metrics, ci

# Set paths
BASE_DIR = "/home/haipd/TurboDiffusion/cosine_similarity_output/evaluate_side_deepface_facenet512/gaussian_blur"
GLOBAL_CSV_PATH = "/home/haipd/TurboDiffusion/cosine_similarity_output/evaluate_side_deepface_facenet512/final_metrics_summary.csv"

levels = ["blurred10", "blurred12", "blurred15"]
THRESHOLD = 0.31
BOOTSTRAP_ITERS = 1000

new_summary_rows = []

for lvl in levels:
    print(f"\n======================================")
    print(f"Merging results for Level: {lvl}")
    print(f"======================================")
    
    # We will reconstruct from the merged CSV we just saved or the backup?
    # Wait, the merged CSV is already saved at BASE_DIR/lvl/identity_comparison_report.csv
    # So we can just read it directly!
    merged_csv_path = os.path.join(BASE_DIR, lvl, "identity_comparison_report.csv")
    if not os.path.exists(merged_csv_path):
        print(f"Error: Merged CSV not found at {merged_csv_path}!")
        continue
        
    df_merged = pd.read_csv(merged_csv_path)
    
    # Compute metrics and bootstrap
    y = df_merged["label"].values
    n = len(df_merged)
    
    base_scores = df_merged["Baseline"].fillna(0.0).values
    wan_scores = df_merged["Wan2.2"].fillna(0.0).values
    gt_scores = df_merged["GroundTruth"].fillna(0.0).values
    
    m_base = compute_metrics(y, base_scores, THRESHOLD)
    m_wan = compute_metrics(y, wan_scores, THRESHOLD)
    m_gt = compute_metrics(y, gt_scores, THRESHOLD)
    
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
        
    report = f"""=== DEEPFACE EVALUATION REPORT (Facenet512) ===
Source Dir   : output_full_new_combined
Noise Type   : gaussian_blur
Noise Level  : {lvl}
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
    report_txt_path = os.path.join(BASE_DIR, lvl, "bootstrap_report.txt")
    with open(report_txt_path, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"Saved merged report: {report_txt_path}")
    
    new_summary_rows.append({
        "Source": "output_full_new_combined",
        "Noise": "gaussian_blur",
        "Level": lvl,
        "Total_Pairs": n,
        "Baseline_F1": round(m_base["F1"], 4),
        "Baseline_F1_CI": f"{b_mean:.4f} [{b_l:.4f}, {b_h:.4f}]",
        "Wan2.2_F1": round(m_wan["F1"], 4),
        "Wan2.2_F1_CI": f"{w_mean:.4f} [{w_l:.4f}, {w_h:.4f}]",
        "Delta_F1": round(d_mean, 4),
        "Delta_F1_CI": f"[{d_l:.4f}, {d_h:.4f}]",
        "Conclusion": result_str
    })

# Now update the global summary CSV:
if os.path.exists(GLOBAL_CSV_PATH):
    df_global = pd.read_csv(GLOBAL_CSV_PATH)
    # Remove all old rows that have Noise == 'gaussian_blur'
    df_global = df_global[df_global["Noise"] != "gaussian_blur"]
    # Append the new merged rows
    df_new_rows = pd.DataFrame(new_summary_rows)
    df_global = pd.concat([df_global, df_new_rows], ignore_index=True)
    
    # Sort again using logical key
    def get_sort_key(row):
        source_order = {"output_full": 0, "output_full_new": 1, "output_full_new_combined": 2}
        s_idx = source_order.get(row["Source"], 99)
        
        noise_order = {
            "gaussian_blur": 0,
            "downup": 1,
            "lowlight": 2,
            "motion": 3,
            "salt-pepper": 4,
            "screen": 5
        }
        n_idx = noise_order.get(row["Noise"], 99)
        
        lvl = str(row["Level"])
        if lvl == "L1":
            l_idx = 0
        elif lvl == "L2":
            l_idx = 1
        elif lvl == "L3":
            l_idx = 2
        elif "10" in lvl:
            l_idx = 10
        elif "12" in lvl:
            l_idx = 12
        elif "15" in lvl:
            l_idx = 15
        else:
            l_idx = 99
        return (s_idx, n_idx, l_idx)
        
    df_global["_sort_key"] = df_global.apply(get_sort_key, axis=1)
    df_global = df_global.sort_values(by="_sort_key").drop(columns=["_sort_key"])
    df_global.to_csv(GLOBAL_CSV_PATH, index=False)
    print(f"\nUpdated global summary at: {GLOBAL_CSV_PATH}")
            
print("\nMerge operation completed successfully!")
