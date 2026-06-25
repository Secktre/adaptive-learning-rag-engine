# src/config.py
import os

# 1. Base Project Directory Resolution
# This dynamically finds where your project lives on whatever computer runs it
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 2. File and Database Paths
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
VECTOR_DB_DIR = os.path.join(BASE_DIR, "data", "database")
QUESTIONS_JSON_PATH = os.path.join(DATA_RAW_DIR, "verbal_questions.json")

# 3. Local Model Selections (Matches our local Ollama and HuggingFace setups)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
LLM_MODEL_NAME = "llama3"

# 4. Ingestion & Partition Settings
# Slicing configurations tailored for granular educational prompt injections
CHUNK_SIZE = 600
CHUNK_OVERLAP = 60

def ensure_environment():
    """Validates and physically constructs required directories on the host system."""
    os.makedirs(DATA_RAW_DIR, exist_ok=True)
    os.makedirs(VECTOR_DB_DIR, exist_ok=True)