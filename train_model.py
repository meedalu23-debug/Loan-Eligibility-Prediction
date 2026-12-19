
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("train_u6lujuX_CVtuZ9i.csv")

# Remove unnecessary column
data = data.drop("Loan_ID", axis=1)

# Separate features and target
X = data.drop("Loan_Status", axis=1)
y = data["Loan_Status"]

# Identify column types
numeric_columns = X.select_dtypes(include=["number"]).columns
categorical_columns = X.select_dtypes(exclude=["number"]).columns

# Process numerical columns
numeric_processor = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# Process text columns
categorical_processor = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_processor, numeric_columns),
    ("categorical", categorical_processor, categorical_columns)
])

# Create complete model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
print("Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model
with open("loan_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel saved successfully!")



