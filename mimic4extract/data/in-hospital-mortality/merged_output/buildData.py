import pandas as pd
import numpy as np
import json

# Paths to your files
train_csv_path = "train_with_report.csv"
val_csv_path = "val_with_report.csv"
test_csv_path = "test_with_report.csv"
reports_lookup_path = "reports_lookup.json"
embeddings_path = "report_embeddings.npy"

# Load the CSVs
train_df = pd.read_csv(train_csv_path)
val_df = pd.read_csv(val_csv_path)
test_df = pd.read_csv(test_csv_path)

# Load report lookup
with open(reports_lookup_path, "r") as f:
    reports_lookup = json.load(f)

# Load embeddings
report_embeddings = np.load(embeddings_path)  # shape: [num_reports, 768]

# Add embeddings to dataframe
def merge_embeddings(df, reports_lookup, embeddings):
    emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    emb_df = pd.DataFrame(0, index=df.index, columns=emb_cols)  # default 0

    for idx, report_file in enumerate(df['period_length']):  # assuming 'period_length' points to the report filename
        report_idx = reports_lookup.get(report_file)
        if report_idx is not None:
            emb_df.loc[idx] = embeddings[report_idx]

    df = df.copy()
    df = pd.concat([df, emb_df], axis=1)
    return df

train_with_embeddings = merge_embeddings(train_df, reports_lookup, report_embeddings)
val_with_embeddings = merge_embeddings(val_df, reports_lookup, report_embeddings)
test_with_embeddings = merge_embeddings(test_df, reports_lookup, report_embeddings)

# Save new CSVs
train_with_embeddings.to_csv("train_with_embeddings.csv", index=False)
val_with_embeddings.to_csv("val_with_embeddings.csv", index=False)
test_with_embeddings.to_csv("test_with_embeddings.csv", index=False)

print(" Datasets with embeddings created.")
