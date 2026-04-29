# src/models/baseline/training_baseline.py    
import logging
from sklearn.pipeline import Pipeline
from src.preprocessor.preprocessing import get_preprocessor

# ======= LOGGING ======
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger

# ====== TRAIN BASLEINE MODELS =====
class BaselineTrainer:
    # Set up
    def __init__(self, task_type):
        self.task_type = task_type

    # Train models
    def trainer_baseline(self, model_dict, x_train, y_train):
        try:
            trained_models_baseline = {}
            for models_baseline, name in model_dict.items():
                if "dummy" in name.lower():
                    pipeline = models_baseline
                else:
                    pipeline = Pipeline([
                        ("preprocessors", get_preprocessor(x_train))
                        ("models", models_baseline)
                    ])

                # Start training
                pipeline.fit(x_train, y_train)
                trained_models_baseline[name] = pipeline
            
            return trained_models_baseline
        except Exception as e:
            logger.error(f"❌ Error Detected {str(e)}", exc_info=True)
            raise e