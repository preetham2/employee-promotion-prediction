import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from category_encoders import TargetEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, classification_report, roc_auc_score, roc_curve, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam



# ----- Load the Dataset -----
data = pd.read_csv("employee_promotion.csv")


# Display the first and last five rows
print("First Five Rows:\n", data.head())
print("\nLast Five Rows:\n", data.tail())

# Print all columns in the dataset
print("\nDataset Columns:", data.columns.tolist())

# Dataset description and shape
print("\nDataset Description:\n", data.describe(include='all'))
print("\nDataset Shape:", data.shape)

# Check for missing values
print("\nMissing Values:\n", data.isnull().sum())

# ----- Task 3.1: Selecting Data -----
# Standardize column names for consistency
data.columns = data.columns.str.lower().str.replace(' ', '_')

# Ensure unique column names by appending a suffix to duplicates
duplicates = data.columns.duplicated(keep=False)
if duplicates.any():
    data.columns = [
        f"{col}_{i}" if is_dup else col 
        for i, (col, is_dup) in enumerate(zip(data.columns, duplicates))
    ]

# Drop irrelevant attributes
if 'employee_id' in data.columns:
    data = data.drop(columns=['employee_id'])

# Retain relevant attributes
relevant_cols = ['department', 'region', 'education', 'gender', 
                 'recruitment_channel', 'no_of_trainings', 'age', 
                 'previous_year_rating', 'length_of_service', 
                 'awards_won', 'avg_training_score', 'is_promoted']
data = data[relevant_cols]

print("\nRelevant Data After Selection:\n", data.head())

# ----- Task 3.2: Cleaning Data -----
# Handling Missing Values
data['education'].fillna(data['education'].mode()[0], inplace=True)
data['previous_year_rating'].fillna(data['previous_year_rating'].mean(), inplace=True)
data['avg_training_score'].fillna(data['avg_training_score'].mean(), inplace=True)

# Outlier Detection and Treatment
def cap_outliers(column):
    Q1 = column.quantile(0.25)
    Q3 = column.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return np.clip(column, lower_bound, upper_bound)

# Apply outlier capping to relevant numerical columns
data['length_of_service'] = cap_outliers(data['length_of_service'])
data['avg_training_score'] = np.clip(data['avg_training_score'], None, 95)
data['age'] = np.clip(data['age'], 20, 65)

# ----- Task 3.3: Constructing New Features -----
# Promotion_Eligibility_Score
data['promotion_eligibility_score'] = (
    0.4 * data['previous_year_rating'] + 
    0.3 * data['avg_training_score'] + 
    0.3 * data['length_of_service']
)

# Training_Effectiveness
data['training_effectiveness'] = (
    data['avg_training_score'] / (data['no_of_trainings'] + 1)
)

# Experience_Level
def categorize_experience(x):
    if x <= 5:
        return 'Junior'
    elif 6 <= x <= 15:
        return 'Mid-Level'
    else:
        return 'Senior'
data['experience_level'] = data['length_of_service'].apply(categorize_experience)

# Performance_Consistency
data['performance_consistency'] = data['previous_year_rating'].rolling(window=3).std().fillna(0)

# Drop original attributes used to create new features
data = data.drop(columns=['no_of_trainings', 'length_of_service'])

# ----- Task 3.5: Formatting Data -----
# One-Hot Encoding
data = pd.get_dummies(data, columns=['gender', 'recruitment_channel'], drop_first=True)

# Label Encoding for 'education'
label_encoder = LabelEncoder()
data['education'] = label_encoder.fit_transform(data['education'])

# Target Encoding for categorical columns
target_encoder = TargetEncoder()
target_encoded_cols = ['region', 'department', 'experience_level']
data[target_encoded_cols] = target_encoder.fit_transform(data[target_encoded_cols], data['is_promoted'])

# MinMax Scaling for Numerical Features
scaler = MinMaxScaler()
numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
data[numeric_cols] = scaler.fit_transform(data[numeric_cols])

# Display Final Dataset Structure
print("\nFinal Dataset Structure:\n", data.head())
print("\nFinal Dataset Shape:", data.shape)

# ----- Final Check for Cleaning -----
print("\nRemaining Missing Values:\n", data.isnull().sum())

# Check for outliers again
def check_outliers(column):
    Q1 = column.quantile(0.25)
    Q3 = column.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = column[(column < lower_bound) | (column > upper_bound)]
    return len(outliers)

outlier_summary = {col: check_outliers(data[col]) for col in numeric_cols}
print("\nOutlier Summary After Cleaning:", outlier_summary)

# ----- Visualizations -----
# Box Plot for Columns with Outliers
outlier_cols = [col for col, count in outlier_summary.items() if count > 0]
plt.figure(figsize=(15, 10))
for i, col in enumerate(outlier_cols):
    plt.subplot(2, len(outlier_cols) // 2 + 1, i + 1)
    sns.boxplot(y=data[col])
    plt.title(f"Box Plot: {col}")
plt.tight_layout()
plt.show()

# Histograms for Numerical Columns
plt.figure(figsize=(15, 15))
for i, col in enumerate(numeric_cols):
    plt.subplot(4, len(numeric_cols) // 4 + 1, i + 1)
    plt.hist(data[col], bins=20, color='skyblue', edgecolor='black')
    plt.title(f"Histogram: {col}")
    plt.xlabel(col)
    plt.ylabel('Frequency')
plt.tight_layout()
plt.show()


# Correlation Matrix Heatmap
plt.figure(figsize=(15, 10))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Correlation Matrix Heatmap After Data Preparation")
plt.show()

# ----- Split Data into Train and Test Sets -----
# Split data into features and target
X = data.drop(columns=['is_promoted'])
y = data['is_promoted']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train = X_train.astype(np.float32)
X_test = X_test.astype(np.float32)
y_train = y_train.astype(np.int32)
y_test = y_test.astype(np.int32)

# Define evaluation function
def evaluate_model(model, X_test, y_test):
    # Predict for all models
    y_pred = model.predict(X_test)

    # Check if it's a Keras model (TensorFlow)
    if isinstance(model, tf.keras.Model):
        y_pred_proba = model.predict(X_test).flatten()
        y_pred = (y_pred_proba > 0.5).astype(int)
    elif hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_pred_proba = None  # fallback if model has no predict_proba

    # Compute metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else "N/A"

    print("\nModel Evaluation:")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"AUC-ROC   : {auc}")


    
    

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Promoted', 'Promoted'], yticklabels=['Not Promoted', 'Promoted'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()
    
    # ROC Curve
    if y_pred_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'Model (AUC = {auc:.4f})')
        plt.plot([0, 1], [0, 1], linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.show()

# Logistic Regression
print("\n--- Logistic Regression ---")
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
evaluate_model(log_model, X_test, y_test)

# Random Forest
print("\n--- Random Forest ---")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
evaluate_model(rf_model, X_test, y_test)

# XGBoost
print("\n--- XGBoost ---")
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train, y_train)
evaluate_model(xgb_model, X_test, y_test)

# Neural Network
print("\n--- Neural Network ---")
nn_model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

nn_model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
nn_model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test), verbose=1)

# Evaluate Neural Network
y_pred_nn_proba = nn_model.predict(X_test).flatten()
y_pred_nn = (y_pred_nn_proba > 0.5).astype("int32")

evaluate_model(nn_model, X_test, y_test)

def plot_model_performance(metrics_dict):
    models = list(metrics_dict.keys())
    metrics = list(metrics_dict[models[0]].keys())
    
    # Convert metric values to a NumPy array for easy plotting
    values = np.array([[metrics_dict[model][metric] for metric in metrics] for model in models])
    
    x = np.arange(len(models))  # Label locations
    width = 0.15  # Width of bars
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, values[:, i], width, label=metric)
    
    ax.set_xlabel("Models")
    ax.set_ylabel("Score")
    ax.set_title("Comparison of Model Performance Metrics")
    ax.set_xticks(x + width * (len(metrics) / 2 - 0.5))
    ax.set_xticklabels(models)
    ax.legend()
    
    plt.show()

# Dictionary to store performance scores for each model
performance_metrics = {
    "Logistic Regression": {
        "Accuracy": accuracy_score(y_test, log_model.predict(X_test)),
        "Precision": precision_score(y_test, log_model.predict(X_test)),
        "Recall": recall_score(y_test, log_model.predict(X_test)),
        "F1-Score": f1_score(y_test, log_model.predict(X_test)),
        "AUC-ROC": roc_auc_score(y_test, log_model.predict_proba(X_test)[:, 1])
    },
    "Random Forest": {
        "Accuracy": accuracy_score(y_test, rf_model.predict(X_test)),
        "Precision": precision_score(y_test, rf_model.predict(X_test)),
        "Recall": recall_score(y_test, rf_model.predict(X_test)),
        "F1-Score": f1_score(y_test, rf_model.predict(X_test)),
        "AUC-ROC": roc_auc_score(y_test, rf_model.predict_proba(X_test)[:, 1])
    },
    "XGBoost": {
        "Accuracy": accuracy_score(y_test, xgb_model.predict(X_test)),
        "Precision": precision_score(y_test, xgb_model.predict(X_test)),
        "Recall": recall_score(y_test, xgb_model.predict(X_test)),
        "F1-Score": f1_score(y_test, xgb_model.predict(X_test)),
        "AUC-ROC": roc_auc_score(y_test, xgb_model.predict_proba(X_test)[:, 1])
    },
    "Neural Network": {
        "Accuracy": accuracy_score(y_test, y_pred_nn),
        "Precision": precision_score(y_test, y_pred_nn),
        "Recall": recall_score(y_test, y_pred_nn),
        "F1-Score": f1_score(y_test, y_pred_nn),
        "AUC-ROC": roc_auc_score(y_test, y_pred_nn_proba)
    }
}

# Plot model performance
plot_model_performance(performance_metrics)