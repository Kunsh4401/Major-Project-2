import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


def train_and_save_model(dataset_path, model_name, target_column):
    
    print(f"Training {model_name}...")

    # Load dataset
    data = pd.read_csv(dataset_path)

    # Remove unnecessary id column if present
    if "id" in data.columns:
        data = data.drop("id", axis=1)

    # Convert categorical columns to numeric
    data = pd.get_dummies(data, drop_first=True)

    # Fill missing values
    data = data.fillna(data.mean())

    # Split features and target
    X = data.drop(target_column, axis=1)
    y = data[target_column]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    # Save model
    with open(f"models/{model_name}.pkl", "wb") as file:
        pickle.dump(model, file)

    print(f"{model_name} saved successfully.\n")


# ------------------------------
# Train All Models
# ------------------------------

# Diabetes
train_and_save_model(
    "datasets/diabetes.csv",
    "diabetes_model",
    "Outcome"
)

# Heart Disease
train_and_save_model(
    "datasets/heart.csv",
    "heart_model",
    "num"
)

# Liver Disease
train_and_save_model(
    "datasets/liver.csv",
    "liver_model",
    "Dataset"
)

# Kidney Disease
train_and_save_model(
    "datasets/kidney.csv",
    "kidney_model",
    "Diagnosis"
)