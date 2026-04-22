# ==========================================================
# 1. Import Libraries
# ==========================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    StandardScaler,
    MinMaxScaler
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import (
    RFE,
    mutual_info_classif
)

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

# ==========================================================
# 2. Load Dataset
# ==========================================================
df = pd.read_csv('customer_churn_prediction_dataset.csv')

print("First 5 Rows")
print(df.head())

print("\nDataset Shape:", df.shape)

# ==========================================================
# 3. Basic Information
# ==========================================================
print("\nDataset Info")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

print("\nStatistical Summary")
print(df.describe(include='all'))

# ==========================================================
# 4. Data Cleaning
# ==========================================================
# Convert TotalCharges to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Median is used because TotalCharges may contain skewed values and outliers
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# Drop customerID because it is not useful for prediction
df.drop('customerID', axis=1, inplace=True)

# ==========================================================
# 5. Exploratory Data Analysis
# ==========================================================

# Churn Distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Churn', data=df)
plt.title('Churn Distribution')
plt.show()

# Churn Percentage
print("\nChurn Distribution Percentage")
print(df['Churn'].value_counts(normalize=True) * 100)

# Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# Histograms
df.hist(figsize=(15,10))
plt.show()

# Boxplots for Outlier Detection
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

for col in numeric_cols:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f'Boxplot of {col}')
    plt.show()

# ==========================================================
# 6. Outlier Treatment using IQR
# ==========================================================
# IQR is used because it is robust to skewed data and extreme values

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
    df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])

# ==========================================================
# 7. Bivariate Analysis
# ==========================================================
features = ['gender', 'Contract', 'InternetService', 'PaymentMethod', 'Partner']

for feature in features:
    plt.figure(figsize=(8,4))
    sns.countplot(x=feature, hue='Churn', data=df)
    plt.title(f'{feature} vs Churn')
    plt.xticks(rotation=45)
    plt.show()

# ==========================================================
# 8. Business Insights
# ==========================================================
print("\nBusiness Insights:")
print("1. Customers with month-to-month contracts churn more.")
print("2. Customers using fiber optic internet churn more.")
print("3. Customers with longer tenure churn less.")
print("4. Customers without tech support churn more.")
print("5. Customers paying by electronic check churn more.")

# ==========================================================
# 9. Feature Engineering
# ==========================================================
df['AvgMonthlySpend'] = df['TotalCharges'] / (df['tenure'] + 1)

df['ServiceCount'] = (
    (df['PhoneService'] == 'Yes').astype(int) +
    (df['MultipleLines'] == 'Yes').astype(int) +
    (df['OnlineSecurity'] == 'Yes').astype(int) +
    (df['OnlineBackup'] == 'Yes').astype(int) +
    (df['DeviceProtection'] == 'Yes').astype(int) +
    (df['TechSupport'] == 'Yes').astype(int) +
    (df['StreamingTV'] == 'Yes').astype(int) +
    (df['StreamingMovies'] == 'Yes').astype(int)
)

df['ContractValue'] = df['MonthlyCharges'] * df['tenure']

# ==========================================================
# 10. Label Encode Target
# ==========================================================
label_encoder = LabelEncoder()
df['Churn'] = label_encoder.fit_transform(df['Churn'])

# ==========================================================
# 11. Define Features and Target
# ==========================================================
X = df.drop('Churn', axis=1)
y = df['Churn']

# ==========================================================
# 12. Train / Validation / Test Split
# ==========================================================
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.1765,
    stratify=y_temp,
    random_state=42
)

print("\nTrain Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Test Shape:", X_test.shape)

# ==========================================================
# 13. Handle Class Imbalance
# ==========================================================
X_encoded = pd.get_dummies(X, drop_first=True)

X_temp_encoded, X_test_encoded, y_temp_encoded, y_test_encoded = train_test_split(
    X_encoded,
    y,
    test_size=0.15,
    stratify=y,
    random_state=42
)

X_train_encoded, X_val_encoded, y_train_encoded, y_val_encoded = train_test_split(
    X_temp_encoded,
    y_temp_encoded,
    test_size=0.1765,
    stratify=y_temp_encoded,
    random_state=42
)

# SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(
    X_train_encoded,
    y_train_encoded
)

# Random Undersampling
undersample = RandomUnderSampler(random_state=42)
X_train_under, y_train_under = undersample.fit_resample(
    X_train_encoded,
    y_train_encoded
)

print("Original Training Shape:", X_train_encoded.shape)
print("SMOTE Shape:", X_train_smote.shape)
print("Undersampled Shape:", X_train_under.shape)

# ==========================================================
# 14. Identify Columns
# ==========================================================
categorical_cols = X.select_dtypes(include=['object']).columns
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns

# ==========================================================
# 15. Preprocessing Pipelines
# ==========================================================
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

numeric_transformer_minmax = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', MinMaxScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numerical_cols),
    ('cat', categorical_transformer, categorical_cols)
])

# ==========================================================
# 16. Correlation-Based Feature Filtering
# ==========================================================
corr_matrix = X_encoded.corr().abs()

upper_triangle = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

high_corr_features = [
    column for column in upper_triangle.columns
    if any(upper_triangle[column] > 0.85)
]

print("\nHighly Correlated Features to Remove")
print(high_corr_features)

# ==========================================================
# 17. Feature Importance using Random Forest
# ==========================================================
rf_temp = RandomForestClassifier(random_state=42)
rf_temp.fit(X_encoded, y)

feature_importance_df = pd.DataFrame({
    'Feature': X_encoded.columns,
    'Importance': rf_temp.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nTop 10 Important Features")
print(feature_importance_df.head(10))

plt.figure(figsize=(10,6))
sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance_df.head(10)
)
plt.title('Top 10 Important Features')
plt.show()

# ==========================================================
# 18. Mutual Information
# ==========================================================
mi_scores = mutual_info_classif(X_encoded, y)

mi_df = pd.DataFrame({
    'Feature': X_encoded.columns,
    'MI Score': mi_scores
}).sort_values(by='MI Score', ascending=False)

print("\nTop Mutual Information Features")
print(mi_df.head(10))

# ==========================================================
# 19. RFE
# ==========================================================
rfe_model = LogisticRegression(max_iter=1000)
rfe = RFE(rfe_model, n_features_to_select=10)

X_rfe = X_encoded.fillna(0)
rfe.fit(X_rfe, y)

rfe_features = pd.DataFrame({
    'Feature': X_encoded.columns,
    'Selected': rfe.support_
})

print("\nRFE Selected Features")
print(rfe_features[rfe_features['Selected'] == True])

# ==========================================================
# 20. Classification Models
# ==========================================================
models = {
    'Logistic Regression': (
        LogisticRegression(max_iter=1000, class_weight='balanced'),
        {
            'model__C': [0.01, 0.1, 1, 10]
        }
    ),
    
    'Decision Tree': (
        DecisionTreeClassifier(random_state=42, class_weight='balanced'),
        {
            'model__max_depth': [3, 5, 10, None],
            'model__min_samples_split': [2, 5, 10]
        }
    ),
    
    'Random Forest': (
        RandomForestClassifier(random_state=42, class_weight='balanced'),
        {
            'model__n_estimators': [100, 200],
            'model__max_depth': [5, 10, None]
        }
    ),
    
    'SVM': (
        SVC(probability=True, class_weight='balanced'),
        {
            'model__C': [0.1, 1, 10],
            'model__kernel': ['linear', 'rbf']
        }
    ),
    
    'KNN': (
        KNeighborsClassifier(),
        {
            'model__n_neighbors': [3, 5, 7, 9]
        }
    )
}

results = []
roc_data = {}

# ==========================================================
# 21. Train and Evaluate Models
# ==========================================================
for name, (model, params) in models.items():
    
    print(f"\nTraining {name}...")
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    
    grid_search = GridSearchCV(
        pipeline,
        param_grid=params,
        cv=5,
        scoring='f1',
        n_jobs=-1
    )
    
    start_time = time.time()
    grid_search.fit(X_train, y_train)
    end_time = time.time()
    
    training_time = end_time - start_time
    best_model = grid_search.best_estimator_
    
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:,1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
        training_time
    ])
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, roc_auc)
    
    print("Best Parameters:", grid_search.best_params_)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("ROC AUC:", roc_auc)
    
    print("\nClassification Report")
    print(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

# ==========================================================
# 22. ROC Curve Comparison
# ==========================================================
plt.figure(figsize=(10,8))

for model_name, (fpr, tpr, roc_auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.show()

# ==========================================================
# 23. Final Comparison Table
# ==========================================================
results_df = pd.DataFrame(results, columns=[
    'Model',
    'Accuracy',
    'Precision',
    'Recall',
    'F1 Score',
    'ROC AUC',
    'Training Time'
])

print("\nFinal Classification Comparison Table")
print(results_df)

# ==========================================================
# 24. Best Model Selection
# ==========================================================
best_model_name = results_df.sort_values(
    by='ROC AUC',
    ascending=False
).iloc[0]['Model']

print("\nBest Model:", best_model_name)

# ==========================================================
# 25. Model Performance Explanation
# ==========================================================
print("\nModel Performance Explanation")
print("1. Logistic Regression performs well when relationships are mostly linear.")
print("2. Decision Tree may overfit because it creates many specific rules.")
print("3. Random Forest generally performs best because it reduces overfitting.")
print("4. SVM works well with complex patterns but is slower.")
print("5. KNN is sensitive to scaling and irrelevant features.")

# ==========================================================
# 26. Top 10 Features for Best Model
# ==========================================================
best_rf = RandomForestClassifier(random_state=42)
best_rf.fit(X_encoded, y)

importance_df = pd.DataFrame({
    'Feature': X_encoded.columns,
    'Importance': best_rf.feature_importances_
}).sort_values(by='Importance', ascending=False)

top10 = importance_df.head(10)

plt.figure(figsize=(10,6))
sns.barplot(data=top10, x='Importance', y='Feature')
plt.title('Top 10 Features Influencing Churn')
plt.show()

# ==========================================================
# 27. Regression Problem
# ==========================================================
X_reg = df.drop('MonthlyCharges', axis=1)
y_reg = df['MonthlyCharges']

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg,
    y_reg,
    test_size=0.2,
    random_state=42
)

categorical_cols_reg = X_reg.select_dtypes(include=['object']).columns
numerical_cols_reg = X_reg.select_dtypes(include=['int64', 'float64']).columns

preprocessor_reg = ColumnTransformer(transformers=[
    ('num', Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), numerical_cols_reg),
    
    ('cat', Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ]), categorical_cols_reg)
])

regression_models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree Regressor': DecisionTreeRegressor(random_state=42),
    'Random Forest Regressor': RandomForestRegressor(random_state=42),
    'SVR': SVR(),
    'KNN Regressor': KNeighborsRegressor()
}

regression_results = []

for name, model in regression_models.items():
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor_reg),
        ('model', model)
    ])
    
    pipeline.fit(X_train_reg, y_train_reg)
    y_pred_reg = pipeline.predict(X_test_reg)
    
    mae = mean_absolute_error(y_test_reg, y_pred_reg)
    mse = mean_squared_error(y_test_reg, y_pred_reg)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_reg, y_pred_reg)
    
    regression_results.append([
        name,
        mae,
        mse,
        rmse,
        r2
    ])

regression_df = pd.DataFrame(regression_results, columns=[
    'Model',
    'MAE',
    'MSE',
    'RMSE',
    'R2 Score'
])

print("\nRegression Comparison Table")
print(regression_df)

# ==========================================================
# 28. Save Results
# ==========================================================
results_df.to_csv('classification_results.csv', index=False)
regression_df.to_csv('regression_results.csv', index=False)
feature_importance_df.to_csv('feature_importance.csv', index=False)

print("\nFiles Saved Successfully")
print("1. classification_results.csv")
print("2. regression_results.csv")
print("3. feature_importance.csv")