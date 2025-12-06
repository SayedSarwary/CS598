import pandas as pd
from pathlib import Path
import numpy as np

# Set paths to train/val/test root folders
train_folder = Path(r"C:\Users\iffat\research\CS598\mimic4extract\data\root\train")
val_folder = Path(r"C:\Users\iffat\research\CS598\mimic4extract\data\root\val")
test_folder = Path(r"C:\Users\iffat\research\CS598\mimic4extract\data\root\test")

def summarize_timeseries(folder):
    all_rows = []
    # Use rglob to recursively find all *_timeseries.csv in subfolders
    for csv_file in folder.rglob("*_timeseries.csv"):
        try:
            df = pd.read_csv(csv_file)
        except:
            print(f"Failed to read {csv_file}")
            continue
        
        # Convert all columns to numeric (non-numeric -> NaN)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Keep only numeric columns
        num_df = df.select_dtypes(include=np.number)
        if num_df.empty:
            continue
        
        # Compute summary stats ignoring NaNs
        summary = num_df.agg(['mean','min','max','std']).transpose()
        summary.columns = [f"{col}_{stat}" for col, stat in zip(summary.index, summary.columns)]
        
        # Flatten to a single row per episode (average across columns)
        summary_row = summary.mean().to_dict()
        
        # Add identifiers
        summary_row['stay'] = csv_file.name
        summary_row['stay_id'] = int(''.join(filter(str.isdigit, csv_file.name.split('_')[0])))
        
        all_rows.append(summary_row)
    
    return pd.DataFrame(all_rows)

# Generate summaries
train_ehr = summarize_timeseries(train_folder)
val_ehr = summarize_timeseries(val_folder)
test_ehr = summarize_timeseries(test_folder)

# Save to CSV
train_ehr.to_csv("train_ehr_summary.csv", index=False)
val_ehr.to_csv("val_ehr_summary.csv", index=False)
test_ehr.to_csv("test_ehr_summary.csv", index=False)

print(" EHR summaries created for train/val/test.")
