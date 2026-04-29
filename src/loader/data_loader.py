# src/loader/data_loader.py
import logging
import traceback
import pandas as pd
from scripts.utils.config import settings
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ====== LOGGING ======
logging.basicConfig(level= logging.INFO,)
logger = logging.getLogger(__name__)

# ====== IMPORTATION ET ENCODAGE DE LA LABEL ======
def load_and_prepare_data():
    try:
        # Load data
        supply = pd.read_excel(settings.DATASET_PATH)

        # Features + label
        x = supply.drop(columns=[settings.TARGET_COLUMN])  # Features
        y = LabelEncoder().fit_transform(supply[settings.TARGET_COLUMN])  # Target

        # Copy data
        x_data = x.copy()
        
        # Train test split
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, random_state=settings.RANDOM_STATE, test_size=settings.TEST_SIZE
        )
        logger.info("✅ Split done")
        return x_train, x_test, y_train, y_test, x_data
    except Exception as e:
        logger.error(f"❌ Error Detected : {e}", exc_info=True)