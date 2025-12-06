import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, roc_curve
import matplotlib.pyplot as plt

# -----------------------------
# Step 0: Load datasets
# -----------------------------
train_with_embeddings = pd.read_csv("train_with_embeddings.csv")
val_with_embeddings = pd.read_csv("val_with_embeddings.csv")
test_with_embeddings = pd.read_csv("test_with_embeddings.csv")

# -----------------------------
# Step 1: Define features
# -----------------------------
# Numeric EHR features only (exclude embeddings and target)
ehr_features = train_with_embeddings.select_dtypes(include=['int64', 'float64']).columns.tolist()
ehr_features = [col for col in ehr_features if col != 'y_true']

# Embedding features
embedding_features = [f"emb_{i}" for i in range(768)]

# Split features for three ablation setups
X_train_ehr = train_with_embeddings[ehr_features]
X_val_ehr = val_with_embeddings[ehr_features]

X_train_emb = train_with_embeddings[embedding_features]
X_val_emb = val_with_embeddings[embedding_features]

X_train_both = pd.concat([X_train_ehr, X_train_emb], axis=1)
X_val_both = pd.concat([X_val_ehr, X_val_emb], axis=1)

# Target
y_train = train_with_embeddings['y_true']
y_val = val_with_embeddings['y_true']

# -----------------------------
# Step 2: Train and evaluate
# -----------------------------
clf = RandomForestClassifier(n_estimators=200, random_state=42)

def train_evaluate(X_train, X_val, y_train, y_val, model_name):
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    y_prob = clf.predict_proba(X_val)[:, 1]
    
    acc = accuracy_score(y_val, y_pred)
    auc_score = roc_auc_score(y_val, y_prob)
    f1 = f1_score(y_val, y_pred)
    
    fpr, tpr, _ = roc_curve(y_val, y_prob)
    
    print(f"{model_name} - Accuracy: {acc:.4f}, AUROC: {auc_score:.4f}, F1: {f1:.4f}")
    
    return acc, auc_score, f1, fpr, tpr

# Dictionary to store results
results = {}

# Train all three setups
results['EHR Only'] = train_evaluate(X_train_ehr, X_val_ehr, y_train, y_val, "EHR Only")
results['Embeddings Only'] = train_evaluate(X_train_emb, X_val_emb, y_train, y_val, "Embeddings Only")
results['EHR + Embeddings'] = train_evaluate(X_train_both, X_val_both, y_train, y_val, "EHR + Embeddings")

# -----------------------------
# Step 3: Plot ROC curves
# -----------------------------
plt.figure(figsize=(8,6))
for model_name, (acc, auc_score, f1, fpr, tpr) in results.items():
    plt.plot(fpr, tpr, label=f"{model_name} (AUROC={auc_score:.2f})")
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()

# -----------------------------
# Step 4: Metrics table
# -----------------------------
metrics_table = pd.DataFrame({
    "Model": list(results.keys()),
    "Accuracy": [results[m][0] for m in results],
    "AUROC": [results[m][1] for m in results],
    "F1-score": [results[m][2] for m in results]
})

print("\n=== Metrics Table ===")
print(metrics_table)
metrics_table.to_csv("ablation_metrics.csv", index=False)
