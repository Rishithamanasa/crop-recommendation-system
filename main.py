import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def get_input(feature, min_val, max_val):
    while True:
        try:
            value = float(input(f"Enter {feature} ({min_val} - {max_val}): "))

            if min_val <= value <= max_val:
                return value

            print(f"Please enter a value between {min_val} and {max_val}")

        except ValueError:
            print("Invalid input! Please enter a numeric value.")


# Load Dataset
df = pd.read_csv("dataset/Crop_recommendation (2).csv")

# Display Dataset Information
print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# Features and Target
X = df.drop("label", axis=1)
y = df["label"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Evaluate Model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\n===== Crop Recommendation System =====\n")

# Input Validation Using Dataset Ranges

N = get_input("Nitrogen (N)", 0, 140)
P = get_input("Phosphorus (P)", 5, 145)
K = get_input("Potassium (K)", 5, 205)

temperature = get_input("Temperature", 8, 44)
humidity = get_input("Humidity", 14, 100)
ph = get_input("pH", 3.5, 10)
rainfall = get_input("Rainfall", 20, 300)

# Prepare Input Data
user_data = [[
    N,
    P,
    K,
    temperature,
    humidity,
    ph,
    rainfall
]]

# Predict Crop
prediction = model.predict(user_data)

print("\n================================")
print("Recommended Crop:", prediction[0].upper())
print("================================")