"""Central configuration for the FraudX Adaptive Fraud Detection Engine."""

from pathlib import Path

# Project root directory (two levels up from src/config.py)
BASE_DIR = Path(__file__).resolve().parent.parent

# Standard project folders
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
APP_DIR = BASE_DIR / "app"

# Default dataset path
RAW_DATA_PATH = DATA_DIR / "creditcard.csv"

# Fixed random seed so results are reproducible across runs
RANDOM_STATE = 42
