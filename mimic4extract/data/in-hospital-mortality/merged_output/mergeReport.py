import pandas as pd

# Load your original train/val/test with report text
train_report = pd.read_csv("train_with_report.csv")
val_report = pd.read_csv("val_with_report.csv")
test_report = pd.read_csv("test_with_report.csv")

# Load numeric EHR summaries
train_ehr = pd.read_csv("train_ehr_summary.csv")
val_ehr = pd.read_csv("val_ehr_summary.csv")
test_ehr = pd.read_csv("test_ehr_summary.csv")

# Merge on 'stay' column
train_merged = pd.merge(train_report, train_ehr, on='stay', how='left')
val_merged = pd.merge(val_report, val_ehr, on='stay', how='left')
test_merged = pd.merge(test_report, test_ehr, on='stay', how='left')

# Check for missing merges
print("Train missing EHR rows:", train_merged['stay_id_y'].isna().sum())
print("Val missing EHR rows:", val_merged['stay_id_y'].isna().sum())
print("Test missing EHR rows:", test_merged['stay_id_y'].isna().sum())

# Keep a consistent stay_id column
train_merged.rename(columns={'stay_id_x':'stay_id'}, inplace=True)
val_merged.rename(columns={'stay_id_x':'stay_id'}, inplace=True)
test_merged.rename(columns={'stay_id_x':'stay_id'}, inplace=True)

# Drop duplicate columns from merge
train_merged = train_merged.drop(columns=['stay_id_y'])
val_merged = val_merged.drop(columns=['stay_id_y'])
test_merged = test_merged.drop(columns=['stay_id_y'])

# Save merged CSVs
train_merged.to_csv("train_with_report_and_ehr.csv", index=False)
val_merged.to_csv("val_with_report_and_ehr.csv", index=False)
test_merged.to_csv("test_with_report_and_ehr.csv", index=False)

print("Train/Val/Test CSVs merged with numeric EHR features.")
