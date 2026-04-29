# other_models/training.py
from observability.logs.logger import get_logger
from src.preprocessor.preprocessing import get_preprocessor
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

# ====== LOGGING ======
logger = get_logger("training.candidate models")

# ====== OTHER MODELS ======
class OthersModelsTrainers:
    # Set up
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = self._select_models()

    # Select models
    def _select_models(self):
        return {
            "random_forest": RandomForestClassifier(random_state=self.random_state),
            "decision_tree": DecisionTreeClassifier(random_state=self.random_state)
        }

    # Train models
    def train(self, x_train, y_train):
        try:
            models_trained = {}
            for name, model in self.models.items():
                preprocessor = get_preprocessor(x_train)
                pipeline = Pipeline([
                    ("preprocessor", preprocessor),
                    ("model", model)
                ])
                pipeline.fit(x_train, y_train)
                models_trained[name] = pipeline
                logger.info("Candidate models trained sucessfully")
            return models_trained
        except Exception as e:
            logger.exception("Training of candidate models failed")