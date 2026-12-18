# ================================
# 🍎 Apple Quality ML Project
# ================================

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score

from sklearn.ensemble import RandomForestClassifier

# ================================
# 1. LOAD DATA
# ================================
df = pd.read_csv("apple_quality.csv")

print("Original Shape:", df.shape)

# ================================
# 2. DATA CLEANING (FIXED)
# ================================

# Remove any row containing unwanted text
df = df[~df.astype(str).apply(lambda row: row.str.contains('Created_by', case=False).any(), axis=1)]

# Drop ID column if exists
if 'A_id' in df.columns:
    df.drop(columns=['A_id'], inplace=True)

# Convert all feature columns to numeric
for col in df.columns:
    if col != 'Quality':
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop missing values
df.dropna(inplace=True)

# Clean target column
df['Quality'] = df['Quality'].astype(str).str.lower().str.strip()

# Encode target
le = LabelEncoder()
df['Quality'] = le.fit_transform(df['Quality'])

print("Cleaned Shape:", df.shape)

# ================================
# 3. SPLIT DATA
# ================================
X = df.drop('Quality', axis=1)
y = df['Quality']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ================================
# 4. MODEL TRAINING
# ================================
model = RandomForestClassifier()

# Hyperparameter tuning
params = {
    'n_estimators': [50, 100],
    'max_depth': [None, 5, 10]
}

grid = GridSearchCV(model, params, cv=5)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("Best Parameters:", grid.best_params_)

# ================================
# 5. EVALUATION
# ================================
y_pred = best_model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

# ================================
# 6. SAVE MODEL + SCALER
# ================================
pickle.dump(best_model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ Model and scaler saved successfully!")

# ================================
# DONE
# ================================