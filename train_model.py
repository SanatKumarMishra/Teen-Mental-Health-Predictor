import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("data/Teen_Mental_Health_Dataset.csv")

# Features and target
X = df.drop("depression_label", axis=1)

y = df["depression_label"]

# One Hot Encoding
X = pd.get_dummies(X, drop_first=True)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model/model.pkl", "wb"))

# Save columns
pickle.dump(X_train.columns, open("model/columns.pkl", "wb"))

print("Model Saved Successfully")