import os

from dotenv import load_dotenv

load_dotenv(".env")


EMBEDDING_MODEL_NAME: str | None = os.getenv("EMBEDDING_MODEL_NAME")
VISION_MODEL_NAME: str | None = os.getenv("VISION_MODEL_NAME")
LLM_NAME: str | None = os.getenv("LLM_NAME")
