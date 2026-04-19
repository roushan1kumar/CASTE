import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# -------------------------
# LOAD DATASET
# -------------------------
file_path = os.path.join("dataset", "dataset.csv")
df = pd.read_csv(file_path)

print("Dataset loaded:", df.shape)

# -------------------------
# LABEL ENCODERS
# -------------------------
le_name = LabelEncoder()
le_caste = LabelEncoder()
le_state = LabelEncoder()
le_reg = LabelEncoder()   # 🔥 FIX ADDED

# -------------------------
# ENCODE CATEGORICAL COLUMNS
# -------------------------
df["Name"] = le_name.fit_transform(df["Name"])
df["Caste"] = le_caste.fit_transform(df["Caste"])
df["State"] = le_state.fit_transform(df["State"])
df["Registration_No"] = le_reg.fit_transform(df["Registration_No"])  # 🔥 FIX

# -------------------------
# REMOVE DOB
# -------------------------
df = df.drop("DOB", axis=1)

# -------------------------
# FEATURES & LABEL
# -------------------------
X = df.drop("Label", axis=1)
y = df["Label"]

# -------------------------
# TRAIN TEST SPLIT
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -------------------------
# MODEL
# -------------------------
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------
# ACCURACY
# -------------------------
acc = model.score(X_test, y_test)
print("Accuracy:", acc)

# -------------------------
# SAVE MODEL
# -------------------------
joblib.dump(model, "model.pkl")

print("Model saved successfully")