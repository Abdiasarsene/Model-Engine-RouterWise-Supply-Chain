# baseline/sotrage_baseline.py  
import logging
import mlflow 
import bentoml
import joblib
import mlflow.sklearn
from scripts.utils.config import settings

# ====== LOGGING =====
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ====== STORE MODELS TRAINED INTO MINIO ======
class BaselineStorageModelsTrained:
    # Set up
    def __init__(self, experiment_name=settings.baseline_experiment):
        
        # Local impor to avoid circular import
        from core.minio_handler_storage import MinIOStorageHandler
        
        # MLflow
        self.mlflow_handler = MinIOStorageHandler("mlflow")
        self.mlflow_handler.setup_backend()
        existing_exp = mlflow.get_experiment_by_name(experiment_name)
        if existing_exp is None:
            mlflow.create_experiment(
                name=experiment_name,
                artifact_location= self.mlflow_handler.artifact_uri
            )
            logger.info(f"✅ MLflow Experiment '{experiment_name}' created on MinIO")
        mlflow.set_experiment(experiment_name)

        # Joblib
        self.joblib_handler = MinIOStorageHandler("joblib")
        self.joblib_handler.setup_backend()
        
        # BentoML
        self.bento_handler =MinIOStorageHandler("bentoml")
        self.bento_handler.setup_backend()
    
    # Start storing models trained on MinIO
    def store_models(self, trained_models_baseline: dict):
        for name, model in trained_models_baseline.items():
            logger.info(f"🔃 Backup of '{model}'")
            
            # MLflow back up 
            try: 
                with mlflow.start_run(run_name=name):
                    mlflow.sklearn.log_model(model, artifact_path="model")
                    logger.info(f"🔃 '{name}' logged MLflow/MinIO")
            except Exception as e:
                logger.error(f"❌ MLflow log failed for '{name}': {str(e)}", exc_info=True)
            
            # Joblib back up 
            try:
                joblib_filename = f"{name}.pkl"
                self.joblib_handler.save_joblib(model, joblib_filename)
                logger.info(f"✅ '{name}' saved Joblib/MinIO")
            except Exception as e:
                logger.error(f"❌ Joblib save failed for '{name}' : {str(e)}", exc_info=True)
            
            # BentoML back up
            try:
                bento_model = bentoml.sklearn.save_model
                self.bento_handler.upload_bentoml_model(bento_model.path, f"bentoml_storage/{name}")
                logger.info(f"✅ '{name}' saved on BentoML/MinIO")
            except Exception as e:
                logger.error(f"❌ BentoML save failed for '{name}' : {str(e)}", exc_info=True)