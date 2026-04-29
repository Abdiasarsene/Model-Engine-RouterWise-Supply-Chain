import shap
import logging
import numpy as np
import pandas as pd
from scripts.utils.config import settings
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from category_encoders import CatBoostEncoder
from eli5.sklearn import PermutationImportance

# Logging
logging.basicConfig(level=logging.INFO)

# Chargement
data = pd.read_csv(settings.full_dataset)

# Split
X = data.drop(columns=[settings.target])
y = LabelEncoder().fit_transform(data[settings.target])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Colonnes
numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()

# Pipelines
numeric_pipeline = Pipeline([
    ('imputer', KNNImputer(n_neighbors=3)),
    ('scaler', MinMaxScaler())
])

categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', CatBoostEncoder())
])

preprocessor = ColumnTransformer([
    ('num', numeric_pipeline, numeric_cols),
    ('cat', categorical_pipeline, categorical_cols)
])

# Modèle
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=settings.random_state,
    n_jobs=-1
)

# Pipeline complet
pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ('model', rf)
])

# Entraînement (uniquement pour importance)
pipeline.fit(X_train, y_train)

# Permutation
perm = PermutationImportance(
    pipeline.named_steps['model'],
    scoring='accuracy',
    random_state=settings.random_state
)

# Transformer X_test
X_test_transformed = pipeline.named_steps['preprocessing'].transform(X_test)

perm.fit(X_test_transformed, y_test)

# Nom des features
def get_feature_names(preprocessor, numeric_cols, categorical_cols):
    return numeric_cols + categorical_cols

feature_names = get_feature_names(preprocessor, numeric_cols, categorical_cols)

# SHAP
explainer = shap.TreeExplainer(pipeline.named_steps['model'])
X_test_df = pd.DataFrame(
    X_test_transformed,
    columns=feature_names
)
shap_values = explainer.shap_values(X_test_df)
shap.summary_plot(shap_values, X_test_df)

# Export
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': perm.feature_importances_
}).sort_values(by='importance', ascending=False)

importance_df.to_excel('./dataset/features_selected_clean.xlsx', index=False)
logging.info("✅ Features exportées avec succès.")