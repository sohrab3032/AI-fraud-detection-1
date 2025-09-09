import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import joblib

# Step 1: Load dataset
df = pd.read_csv(r"D:\important\Desktop\fraud_detection_project\creditcard.csv")

# Step 2: Split into features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Step 3: Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 4: Train the model (clean — no outdated params)
model = XGBClassifier(eval_metric='logloss')
model.fit(X_train, y_train)

# Step 5: Save the model
joblib.dump(model, r"D:\important\Desktop\fraud_detection_project\xgb_model.pkl")

# Step 6: Confirm success (NO EMOJI!)
print("Model trained and saved successfully as xgb_model.pkl")
