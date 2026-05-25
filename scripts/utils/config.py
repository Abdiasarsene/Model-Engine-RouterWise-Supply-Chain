# utils/config.py 
from pydantic_settings import BaseSettings, SettingsConfigDict

# ====== SETTINGS ======
class Settings(BaseSettings):
    # Data + Others
    dataset_one: str
    dataset_two: str
    full_dataset: str
    target: str
    random_state: int
    test_size: int

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


def get_settings():
    return Settings()

settings = get_settings()