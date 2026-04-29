# core/minio_config.py
import io 
import logging
from minio import Minio
from utils.config import settings

# ====== LOGGING ======
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ====== INITIALIZE MINIO CLIENT ======
client = Minio(
    settings.mlflow_s3_endpoint,
    access_key=settings.minio_access_key,
    secret_key=settings.minio_access_password,
    secure=False
)

# ====== DEFINE BUCKET & PREFIXE ======
MINIO_BUCKET = settings.minio_bucket
PREFIXES= [
    "mlflow_storage/",
    "bentoml_storage/",
    "joblib_storage/"
]

# ====== CREATE BUCKET AND PREFIXE =====
def setup_minio_structure():
    try:
        # Check and create the main bucket
        if not client.bucket_exists(MINIO_BUCKET):
            client.make_bucket(MINIO_BUCKET)
            logger.info(f"✅ Bucket {MINIO_BUCKET} created in MinIO")
        else:
            logger.info(f"✅ {MINIO_BUCKET}'s bucket already exists")
        
        # Create prefixe
        for prefix in PREFIXES:
            marker_object = f"{prefix}.keep"
            if not object_exists(marker_object):
                client.put_object(
                    MINIO_BUCKET,
                    marker_object,
                    data=io.BytesIO(b""),
                    length=0,
                    content_type="text/plain"
                )
                logger.info(f"📂 Prefix '{prefix}' initialized in '{MINIO_BUCKET}'.")
    except Exception as e:
        logger.error(f"❌ Error Detected : {str(e)}", exc_info=True)

def object_exists(object_name: str)  -> bool:
    try:
        client.stat_object(MINIO_BUCKET, object_name)
        return True
    except Exception:
        return False

# ====== RUN ======
if __name__ == "__main__":
    setup_minio_structure()