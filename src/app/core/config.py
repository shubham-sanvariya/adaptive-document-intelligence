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
    TEST_DATABASE_URL: str

    # Add more as needed:
    # OPENAI_API_KEY: str
    # SECRET_KEY: str


settings = Settings() # type: ignore