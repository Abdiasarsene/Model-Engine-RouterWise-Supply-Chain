# src/preprocessor/preprocessing.py
from observability.logs.logger import get_logger
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from category_encoders import CatBoostEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler

# ====== LOGGING ======
logger = get_logger("preprocessing")

# ====== PREPROCESS ======
def get_preprocessor(x_data, y=None):
    try:
        # Separate cat & num features
        num_col = x_data.select_dtypes(include=["int64", "float64"]).columns.tolist()
        cat_col = x_data.select_dtypes(include=["object"]).columns.tolist()
        
        # Pipeline
        num_transformer = Pipeline([
            ('imputer', KNNImputer(n_neighbors=3)),
            ('scaler', MinMaxScaler()),
        ])

        cat_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', CatBoostEncoder())
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', num_transformer, num_col),
                ('cat', cat_transformer, cat_col)
            ]
        )
        logger.info("Preprocessing done")
        return preprocessor
    except Exception as e:
        logger.exception("Preprocessing failed")
        raise e