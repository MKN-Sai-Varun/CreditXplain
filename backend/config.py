from pydantic_settings import BaseSettings
from pydantic import ConfigDict
from pathlib import Path

class Settings(BaseSettings):
    model_config = ConfigDict(env_file=".env", case_sensitive=True)
    
    APP_NAME: str = "CreditXplain API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    SECRET_KEY: str = "creditxplain-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24
    
    DATABASE_URL: str = "sqlite:///./creditxplain.db"
    
    BASE_DIR: Path = Path(__file__).parent.parent
    MODELS_DIR: Path = BASE_DIR / "models"
    DATA_DIR: Path = BASE_DIR / "data" / "processed"
    REPORTS_DIR: Path = BASE_DIR / "reports"
    UPLOAD_DIR: Path = BASE_DIR / "uploads"
    
    MODEL_PATH: Path = MODELS_DIR / "final_lgbm.pkl"
    SCALER_PATH: Path = MODELS_DIR / "scaler.pkl"
    CONTINUOUS_COLS_PATH: Path = MODELS_DIR / "continuous_cols.pkl"
    
    # Band cutoffs from models/final_model_card.json, used to price loans within a band
    APPROVE_THRESHOLD: float = 0.0351
    REJECT_THRESHOLD: float = 0.1190
    
    # eligibility rules checked before the model (illustrative policy, see eligibility_service)
    MIN_ADULT_AGE: int = 18
    NO_INCOME_TYPES: list = ["Student", "Unemployed"]
    GUARDIAN_RELATIONSHIPS: list = ["parent", "legal_guardian", "other"]
    INCOME_TYPES: list = ["Working", "Commercial associate", "State servant", "Businessman", "Pensioner",
                          "Student", "Unemployed", "Maternity leave"]

    FAIRNESS_DPD_THRESHOLD: float = 0.1
    
    BASE_INTEREST_RATE: float = 0.10
    RISK_RATE_SPREAD: dict = {
        "APPROVE": 0.02,
        "REVIEW": 0.05,
        "REJECT": 0.08
    }
    
    TENURE_OPTIONS: list = [12, 24, 36, 48, 60]
    DEFAULT_TENURE_MONTHS: int = 12

    RECOURSE_LEVERS: list = ["credit", "income", "tenure", "wait"]
    WAIT_OPTIONS: list = [0, 3, 6, 12]
    MAX_LOAN_REDUCTION: float = 0.5

    # List options that survive retrained models first (bootstrap models 1-5, if present)
    ROBUST_RECOURSE: bool = True

    MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024
    ALLOWED_UPLOAD_TYPES: dict = {
        "application/pdf": ".pdf",
        "image/png": ".png",
        "image/jpeg": ".jpg",
    }

    CORS_ORIGINS: list = [
        "http://localhost:3000",
        "http://localhost:3001",
    ]

settings = Settings()
