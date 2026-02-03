from pydantic import BaseModel


class Settings(BaseModel):
    API_V1_STR: str = "/api"
    PROJECT_NAME: str = "Quran Recitation Evaluation System"
    VERSION: str = "0.1.0"

    # Audio settings
    AUDIO_SAMPLE_RATE: int = 16000
    AUDIO_CHANNELS: int = 1
    AUDIO_FORMAT: str = "wav"

    # Data paths
    BASE_DIR: str = "."
    DATA_DIR: str = "./data"
    SURAH_DATA_FILE: str = "surahs.json"
    TAJWEED_RULES_FILE: str = "tajweed_rules.json"
    MAKHRAJ_MAP_FILE: str = "makhraj_map.json"

    # Scoring weights
    LETTER_WEIGHT: float = 0.25
    MAKHRAJ_WEIGHT: float = 0.25
    TAJWEED_WEIGHT: float = 0.25
    MADD_WEIGHT: float = 0.15
    WAQF_WEIGHT: float = 0.10


settings = Settings()
