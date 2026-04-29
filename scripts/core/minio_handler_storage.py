# core/handler_storage.py
import os
import logging
import mlflow
import joblib
import s3fs
from scripts.core.minio_config import PROJECT_BUCKET
from scripts.utils.config import settings

# ====== LOGGING =====
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ====== STORE IN MINIO ======
class MinIOStorageHandler:

    def __init__(self, backend: str):
        self.backend = backend.lower()
        self.prefix_map = {
            "mlflow": "mlflow_storage/",
            "joblib": "joblib_storage/"
        }

        if self.backend not in self.prefix_map:
            raise ValueError(f"Unrecognized backend: {self.backend}")

        self.prefix = self.prefix_map[self.backend]
        self.artifact_uri = f"s3://{PROJECT_BUCKET}/{self.prefix}"

        # s3fs filesystem (only for Joblib)
        if self.backend == "joblib":
            self.fs = s3fs.S3FileSystem(
                key=settings.minio_access_key,
                secret=settings.minio_secret_key,
                client_kwargs={"endpoint_url": settings.mlflow_s3_endpoint_uri}
            )

    # ====== Setup backend ======
    def setup_backend(self):
        if self.backend == "mlflow":
            self._setup_mlflow()
        elif self.backend == "joblib":
            self._setup_joblib()
        else:
            raise ValueError(f"Backend '{self.backend}' not supported.")

    # ====== MLflow ======
    def _setup_mlflow(self):
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.mlflow_s3_endpoint_uri
        os.environ["AWS_ACCESS_KEY_ID"] = settings.minio_access_key
        os.environ["AWS_SECRET_ACCESS_KEY"] = settings.minio_secret_key
        mlflow.set_tracking_uri(settings.mlflow_server)
        logger.info(f"✅ MLflow configured for MinIO ({self.artifact_uri})")

    # ====== Joblib ======
    def _setup_joblib(self):
        logger.info(f"✅ Joblib target path: {self.artifact_uri}")

    # ====== Joblib Save/Load directement sur MinIO ======
    def save_joblib(self, obj, filename: str):
        path = f"{PROJECT_BUCKET}/{self.prefix}{filename}"
        with self.fs.open(f"s3://{path}", 'wb') as f:
            joblib.dump(obj, f)
        logger.info(f"💾 Joblib object saved to {path}")

    def load_joblib(self, filename: str):
        path = f"{PROJECT_BUCKET}/{self.prefix}{filename}"
        with self.fs.open(f"s3://{path}", 'rb') as f:
            obj = joblib.load(f)
        logger.info(f"📂 Joblib object loaded from {path}")
        return obj

    # ====== Upload simple file ======
    def upload_file(self, local_path: str, remote_path: str):
        if self.backend not in ["joblib"]:
            raise ValueError("upload_file only supported for joblib or bentoml backends")
        fs = s3fs.S3FileSystem(
            key=settings.minio_access_key,
            secret=settings.minio_secret_key,
            client_kwargs={"endpoint_url": settings.mlflow_s3_endpoint_uri}
        )
        fs.put(local_path, f"s3://{PROJECT_BUCKET}/{remote_path}")
        logger.info(f"✅ {local_path} uploaded to s3://{PROJECT_BUCKET}/{remote_path}")