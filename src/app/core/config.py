from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    APP_NAME: str = "Adaptive Document Intelligence"
    DEBUG: bool = False

    # Database
    DATABASE_URL: str
    TEST_DATABASE_URL : str

    # Model
    GENERATION_MODEL: str = "gemma4:latest-64k"

    # Embeddings
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    EMBEDDING_MODEL: str = "nomic-embed-text"


settings = Settings()  # type: ignore[call-arg]