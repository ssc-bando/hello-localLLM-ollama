"""Configuration constants and environment settings for the code reviewer."""

import os
from pathlib import Path

OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
OLLAMA_EMBED_MODEL: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

GITLAB_URL: str = os.getenv("GITLAB_URL", "http://mugy:8181").rstrip("/")
GITLAB_TOKEN: str = os.getenv("GITLAB_TOKEN", "")

GITBUCKET_URL: str = os.getenv("GITBUCKET_URL", "http://mugy:9000").rstrip("/")
GITBUCKET_TOKEN: str = os.getenv("GITBUCKET_TOKEN", "")

REVIEWER_DATA_DIR: Path = Path(
    os.getenv("REVIEWER_DATA_DIR", str(Path(__file__).resolve().parent / "data"))
)

TARGET_EXTENSIONS: dict[str, str] = {
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".py": "python",
}

DEFAULT_EXCLUDED_PROJECTS: tuple[str, ...] = (
    "s-bando/nakanosanlearning",
    "develop_new_employee_training/",
)
