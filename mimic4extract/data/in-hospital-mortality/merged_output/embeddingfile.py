import pandas as pd
import numpy as np
import json

# Load CSV
train_df = pd.read_csv("train_with_report.csv", header=None)  # no header
val_df = pd.read_csv("val_with_report.csv", header=None)
test_df = pd.read_csv("test_with_report.csv", header=None)

# Assign column names
# Assuming format: stay, period_length, stay_id, y_true, report_text
for df in [train_df, val_df, test_df]:
    df.columns = ['stay', 'period_length', 'stay_id', 'y_true', 'report_text']

# Load report texts and embeddings
with open("report_texts.json", "r", encoding="utf-8") as f:
    report_texts = json.load(f)
embeddings = np.load("report_embeddings.npy")  # shape: [num_reports, 768]

# Map report text to embedding
report_to_emb = {text: emb for text, emb in zip(report_texts, embeddings)}

def add_embeddings(df):
    emb_cols = [f"emb_{i}" for i in range(768)]
    all_embs = []
    for text in df['report_text']:
        emb = report_to_emb.get(text, np.zeros(768))
        all_embs.append(emb)
    emb_df = pd.DataFrame(all_embs, columns=emb_cols)
    df = pd.concat([df.reset_index(drop=True), emb_df], axis=1)
    return df

# Add embeddings
train_with_emb = add_embeddings(train_df)
val_with_emb = add_embeddings(val_df)
test_with_emb = add_embeddings(test_df)

# Save
train_with_emb.to_csv("train_with_embeddings.csv", index=False)
val_with_emb.to_csv("val_with_embeddings.csv", index=False)
test_with_emb.to_csv("test_with_embeddings.csv", index=False)

print(" Embeddings added. train/val/test_with_embeddings.csv ready.")
