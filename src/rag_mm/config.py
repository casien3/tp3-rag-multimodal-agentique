"""Configuration centrale du projet (modifiable via variables d'environnement)."""

from __future__ import annotations

import os
from pathlib import Path

# Racine du dépôt : .../rag-multimodal-agentique
ROOT_DIR = Path(__file__).resolve().parents[2]

# --- Données --------------------------------------------------------------
DEFAULT_PDF = ROOT_DIR / "data" / "pdfs" / "attention_is_all_you_need.pdf"
OUTPUT_DIR = Path(os.getenv("RAG_OUTPUT_DIR", ROOT_DIR / "resultats_pdf"))
TEXT_DIR = OUTPUT_DIR / "textes"
IMAGE_DIR = OUTPUT_DIR / "images"
CHROMA_DIR = Path(os.getenv("RAG_CHROMA_DIR", ROOT_DIR / "chroma_pdf"))

# --- CLIP -----------------------------------------------------------------
CLIP_MODEL_NAME = os.getenv("CLIP_MODEL_NAME", "ViT-B-32")
CLIP_PRETRAINED = os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k")

# Changer de modèle => changer de collection (espaces vectoriels incompatibles).
COLLECTION_NAME = os.getenv("RAG_COLLECTION", "pdf_clip_vit_b32")

# --- Découpage du texte ---------------------------------------------------
# CLIP accepte au maximum 77 tokens : on découpe en fragments de 60 tokens
# avec 10 tokens de chevauchement.
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", 60))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", 10))

# Images plus petites que ce seuil (en pixels) = logos / puces : ignorées.
MIN_IMAGE_SIZE = int(os.getenv("RAG_MIN_IMAGE_SIZE", 32))

# --- LLM de l'agent (open source, via Ollama) -----------------------------
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".jp2"}


def to_portable_path(path: str | Path) -> str:
    """Chemin relatif à la racine du dépôt (POSIX) si possible.

    Stocker des chemins relatifs rend la base ChromaDB utilisable sur une
    autre machine (Windows, Linux, macOS).
    """
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return path.as_posix()


def from_portable_path(path: str | Path) -> Path:
    """Inverse de :func:`to_portable_path`."""
    path = Path(path)
    return path if path.is_absolute() else ROOT_DIR / path
