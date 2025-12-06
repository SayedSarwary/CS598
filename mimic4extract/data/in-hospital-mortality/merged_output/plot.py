import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, roc_curve
import matplotlib.pyplot as plt

# --- Load datasets ---
train = pd.read_csv("train_with_embeddings.csv")
val = pd.read_csv("val_with_embeddings.csv")

# --- Target column ---
target_col = 'y_true'

# --- Explicit EHR features (placeholders) ---
ehr_features = ['period_length', 'stay_id']

# Convert EHR features to numeric
for col in ehr_features:
    train[col] = pd.to_numeric(train[col], errors='coerce').fillna(0)
    val[col] = pd.to_numeric(val[col], errors='coerce').fillna(0)

# --- Embeddings-only features ---
emb_features = [col for col in train.columns if col.startswith('emb_')]

# --- Ensure target is binary numeric ---
y_train = pd.to_numeric(train[target_col], errors='coerce').fillna(0).astype(int)
y_val = pd.to_numeric(val[target_col], errors='coerce').fillna(0).astype(int)

# --- Helper function ---
def train_evaluate(X_train, X_val, y_train, y_val, name):
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    # Use predict_proba if available
    y_proba = clf.predict_proba(X_val)[:,1] if hasattr(clf, "predict_proba") else y_pred
    acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred, average='binary')  # explicitly binary
    try:
        auroc = roc_auc_score(y_val, y_proba)
    except:
        auroc = np.nan
    return {'model': name, 'accuracy': acc, 'auroc': auroc, 'f1': f1}, y_val, y_proba

# --- Prepare train/val datasets ---
X_train_ehr = train[ehr_features]
X_val_ehr = val[ehr_features]

X_train_emb = train[emb_features]
X_val_emb = val[emb_features]

X_train_comb = train[ehr_features + emb_features]
X_val_comb = val[ehr_features + emb_features]

# --- Train models ---
results = {}

results['EHR Only'], y_val_ehr, y_proba_ehr = train_evaluate(X_train_ehr, X_val_ehr, y_train, y_val, "EHR Only")
results['Embeddings Only'], y_val_emb, y_proba_emb = train_evaluate(X_train_emb, X_val_emb, y_train, y_val, "Embeddings Only")
results['EHR + Embeddings'], y_val_comb, y_proba_comb = train_evaluate(X_train_comb, X_val_comb, y_train, y_val, "EHR + Embeddings")

# --- Create results table ---
res_df = pd.DataFrame([results[k] for k in results])
print("=== Ablation Study Results ===")
print(res_df)

# --- Plot ROC curves ---
plt.figure(figsize=(8,6))
for k, y_true, y_proba in zip(
    ['EHR Only', 'Embeddings Only', 'EHR + Embeddings'],
    [y_val_ehr, y_val_emb, y_val_comb],
    [y_proba_ehr, y_proba_emb, y_proba_comb]
):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_score = roc_auc_score(y_true, y_proba)
    plt.plot(fpr, tpr, label=f"{k} (AUROC={auc_score:.2f})")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves for Ablation Study")
plt.legend()
plt.show()
