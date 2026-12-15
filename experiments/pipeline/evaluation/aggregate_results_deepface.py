import os
import glob
import re
import pandas as pd

OUTPUT_DIR = "/home/haipd/TurboDiffusion/cosine_similarity_output/evaluate_side_deepface_facenet512"
report_files = glob.glob(os.path.join(OUTPUT_DIR, "**/bootstrap_report.txt"), recursive=True)

if not report_files:
    print("No bootstrap reports found!")
    exit(1)

def parse_bootstrap_report(path):
    with open(path, "r", encoding="utf-8") as fh:
        content = fh.read()
        
    try:
        source = re.search(r"Source Dir\s+:\s+(.*)", content).group(1).strip()
        noise = re.search(r"Noise Type\s+:\s+(.*)", content).group(1).strip()
        level = re.search(r"Noise Level\s+:\s+(.*)", content).group(1).strip()
        total_pairs = int(re.search(r"Total Pairs\s+:\s+(\d+)", content).group(1).strip())
        
        baseline_f1 = float(re.search(r"- Baseline\s+:\s+F1=([\d\.]+)", content).group(1).strip())
        wan_f1 = float(re.search(r"- Wan2.2\s+:\s+F1=([\d\.]+)", content).group(1).strip())
        
        baseline_ci = re.search(r"- Baseline F1 CI:\s+(.*)", content).group(1).strip()
        wan_ci = re.search(r"- Wan2.2 F1 CI\s+:\s+(.*)", content).group(1).strip()
        
        delta_mean = float(re.search(r"- Mean Delta F1\s+:\s+([\+\-\d\.]+)", content).group(1).strip())
        delta_ci = re.search(r"- 95% CI\s+:\s+(.*)", content).group(1).strip()
        conclusion = re.search(r"- Conclusion\s+:\s+(.*)", content).group(1).strip()
        
        return {
            "Source": source,
            "Noise": noise,
            "Level": level,
            "Total_Pairs": total_pairs,
            "Baseline_F1": baseline_f1,
            "Baseline_F1_CI": baseline_ci,
            "Wan2.2_F1": wan_f1,
            "Wan2.2_F1_CI": wan_ci,
            "Delta_F1": delta_mean,
            "Delta_F1_CI": delta_ci,
            "Conclusion": conclusion
        }
    except Exception as e:
        print(f"Error parsing {path}: {e}")
        return None

rows = []
for path in report_files:
    # Skip any files in logs dir if any
    if "logs" in path:
        continue
    parsed = parse_bootstrap_report(path)
    if parsed:
        rows.append(parsed)

merged_df = pd.DataFrame(rows)

# Logical sorting helper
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

merged_df["_sort_key"] = merged_df.apply(get_sort_key, axis=1)
merged_df = merged_df.sort_values(by="_sort_key").drop(columns=["_sort_key"])

# Save to final CSV
final_csv_path = os.path.join(OUTPUT_DIR, "final_metrics_summary.csv")
merged_df.to_csv(final_csv_path, index=False)
print(f"Aggregated summary saved to: {final_csv_path}")

# Print markdown table manually
print("\n--- Consolidated Metrics Summary ---\n")
headers = list(merged_df.columns)
print("| " + " | ".join(headers) + " |")
print("| " + " | ".join(["---"] * len(headers)) + " |")
for _, row in merged_df.iterrows():
    vals = [str(x) for x in row.values]
    print("| " + " | ".join(vals) + " |")
