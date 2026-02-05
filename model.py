import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Load data
data = pd.read_csv("dataset.csv")

# Encode target
encoder = LabelEncoder()
data["crowd_level"] = encoder.fit_transform(data["crowd_level"])

X = data[["hour", "traffic_level", "user_count"]]
y = data["crowd_level"]

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# Save model & encoder
joblib.dump(model, "crowd_model.pkl")
joblib.dump(encoder, "encoder.pkl")

print("✅ Model trained and saved successfully")
