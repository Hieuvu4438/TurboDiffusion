#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
merge_deepface_shards.py

Gộp các file ALL_metrics_summary_shard_*.csv thành một file ALL_metrics_summary.csv duy nhất.
"""

import os
import pandas as pd

OUTPUT_ROOT = "/home/haipd/TurboDiffusion/cosine_similarity_output/evaluate_side_deepface_facenet512"

def main():
    dfs = []
    # Quét tất cả các file shard summary
    for f in os.listdir(OUTPUT_ROOT):
        if f.startswith("ALL_metrics_summary_shard_") and f.endswith(".csv"):
            csv_path = os.path.join(OUTPUT_ROOT, f)
            try:
                dfs.append(pd.read_csv(csv_path))
                print(f"Loaded: {f}")
            except Exception as e:
                print(f"Error loading {f}: {e}")
                
    if dfs:
        combined = pd.concat(dfs, ignore_index=True)
        # Sắp xếp lại để dễ theo dõi
        combined = combined.sort_values(by=["Source", "Noise", "Level"])
        combined_path = os.path.join(OUTPUT_ROOT, "ALL_metrics_summary.csv")
        combined.to_csv(combined_path, index=False)
        print(f"\n Combined summary saved successfully to: {combined_path}")
        print("\n" + "=" * 90)
        print(" ★ FINAL AGGREGATE SUMMARY TABLE ★")
        print("=" * 90)
        print(combined.to_string(index=False))
        print("=" * 90)
    else:
        print("No shard summaries found to merge.")

if __name__ == "__main__":
    main()
