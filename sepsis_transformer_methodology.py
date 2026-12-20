import os
import glob
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

print("=" * 60)
print("MODULE: ICU CLINICAL DATA PREPROCESSING & TRANSFORMER MODEL")
print("=" * 60)

# Auto-detect CSV file in current session directory
csv_candidates = glob.glob('*sepsis*.csv')
if not csv_candidates:
    raise FileNotFoundError("Could not find sepsis CSV file. Please upload the CSV in the Files panel on the left.")
csv_path = csv_candidates[0]
print(f"[+] Found dataset file: {csv_path}")

df = pd.read_csv(csv_path)
print(f"[+] Loaded Dataset: {df.shape[0]} patients, {df.shape[1]} raw attributes")

# Encode gender
df['gender'] = df['gender'].map({'M': 1, 'F': 0}).fillna(0)

# Drop administrative and non-clinical identifier columns
drop_cols = ['subject_id', 'sepsis_label', 'hospital_admit_source', 'day_of_week', 'insurance', 'ethnicity']
feature_cols = [c for c in df.columns if c not in drop_cols]

X = df[feature_cols].copy()
y = df['sepsis_label'].values

print(f"[+] Extracted Clinical Features: {len(feature_cols)} parameters")
print(f"[+] Sepsis Class Distribution -> Non-Sepsis: {(y == 0).sum()}, Sepsis: {(y == 1).sum()}")

# Missing value imputation & standardization
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42, stratify=y
)
print(f"[+] Train Set: {X_train.shape[0]} samples | Test Set: {X_test.shape[0]} samples")

# PyTorch Transformer Classifier
class ClinicalTransformerClassifier(nn.Module):
    def __init__(self, num_features, d_model=32, nhead=2, num_layers=2):
        super(ClinicalTransformerClassifier, self).__init__()
        self.feature_embedding = nn.Linear(1, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=64,
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x = x.unsqueeze(-1)
        x_emb = self.feature_embedding(x)
        transformer_out = self.transformer(x_emb)
        pooled = transformer_out.mean(dim=1)
        logits = self.classifier(pooled).squeeze(-1)
        return logits

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ClinicalTransformerClassifier(num_features=len(feature_cols)).to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32))

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

print("\n[+] Training Transformer Model...")
epochs = 5
for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * batch_x.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)
    print(f"    Epoch [{epoch}/{epochs}] - Loss: {epoch_loss:.4f}")

# Evaluation & Predictions
model.eval()
raw_preds = []
targets = []

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(device)
        probs = torch.sigmoid(model(batch_x))
        raw_preds.extend(probs.cpu().numpy())
        targets.extend(batch_y.numpy())

raw_preds = np.array(raw_preds)
targets = np.array(targets)
binary_preds = (raw_preds >= 0.5).astype(int)

print("\n" + "=" * 60)
print("EVALUATION METRICS")
print("=" * 60)
print(f"ROC-AUC Score: {roc_auc_score(targets, raw_preds):.4f}")
print("\nClassification Report:")
print(classification_report(targets, binary_preds, target_names=["Low Risk (0)", "High Risk Sepsis (1)"]))

print("=" * 60)
print("ICU PATIENT EARLY WARNING MONITORING (SAMPLE OUTPUT)")
print("=" * 60)

sample_indices = range(20)
for idx in sample_indices:
    score = raw_preds[idx]
    actual = targets[idx]
    status = "CRITICAL: HIGH SEPSIS RISK" if score >= 0.5 else "NORMAL: LOW RISK"
    print(f"Patient Record #{idx+1:02d} | Risk Score: {score*100:5.2f}% | Actual: {int(actual)} | Alert: {status}")