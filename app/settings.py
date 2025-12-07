# app/settings.py
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional

class Settings(BaseSettings):
    PROJECT: str = Field(default="capstone2-project-474209")
    GCS_BUCKET: str = Field(default="upstage-storage-bucket")
    GOOGLE_APPLICATION_CREDENTIALS: Optional[str] = None  # 로컬만 필요

    class Config:
        env_file = ".env"

settings = Settings()
