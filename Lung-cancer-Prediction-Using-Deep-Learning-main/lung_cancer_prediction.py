from pathlib import Path
import pickle

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

DATA_PATH = Path(__file__).with_name("survey lung cancer.csv")
MODEL_PATH = Path(__file__).with_name("lung_cancer_model.pkl")

# Load the dataset
df = pd.read_csv(DATA_PATH)

# Drop duplicates if any
df = df.drop_duplicates()

# Encode categorical variables
label_encoder = LabelEncoder()
df['GENDER'] = label_encoder.fit_transform(df['GENDER'])
target_encoder = LabelEncoder()
df['LUNG_CANCER'] = target_encoder.fit_transform(df['LUNG_CANCER'])

X = df.drop('LUNG_CANCER', axis=1)
y = df['LUNG_CANCER']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Scale the features
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create a neural network model using scikit-learn
model = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True,
    n_iter_no_change=20,
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=target_encoder.classes_, zero_division=0))

with open(MODEL_PATH, 'wb') as f:
    pickle.dump(
        {
            'model': model,
            'scaler': scaler,
            'gender_encoder': label_encoder,
            'target_encoder': target_encoder,
            'feature_columns': list(X.columns),
        },
        f,
    )
print(f"Model saved to {MODEL_PATH.name}")