# src/models/automl/train_automl.py
from observability.logs.logger import get_logger
from flaml import AutoML
from src.preprocessor.preprocessing import get_preprocessor

# ====== LOGGGING ======
logger = get_logger("training.candidate models")

# ====== TRAIN AUTOML MODELS ======
class TrainAutoML:
    def __init__(self, time_budget=300):
        self.time_budget = time_budget
        self.automl = None
        self.preprocessor = None

    def run(self, x_train, y_train):
        try: 
            # Preprocessing
            self.preprocessor = get_preprocessor(x_train)
            X_train_proc = self.preprocessor.fit_transform(x_train, y_train)

            # Train AutoML
            self.automl = AutoML()
            settings = {
                "time_budget": self.time_budget,
                "task": "classification",
                "metric": "roc_auc",
            }

            self.automl.fit(X_train_proc, y_train, **settings)
            return self.automl, self.preprocessor
        except Exception as e:
            logger.exception("AutoML's training failed")
            raise e