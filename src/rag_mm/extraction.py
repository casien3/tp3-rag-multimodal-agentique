"""Étape 1 — Extraction du contenu multimodal d'un PDF (texte et images)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


@dataclass
class ExtractionResult:
    pdf: Path
    pages: int = 0
    text_files: list[Path] = field(default_factory=list)
    image_files: list[Path] = field(default_factory=list)
    pages_without_text: list[int] = field(default_factory=list)
    full_text_file: Path | None = None


def extract_pdf(
    pdf_path: str | Path = config.DEFAULT_PDF,
    output_dir: str | Path = config.OUTPUT_DIR,
    min_image_size: int = config.MIN_IMAGE_SIZE,
) -> ExtractionResult:
    """Extrait le texte (un fichier par page + un fichier global) et les images.

    Arborescence produite (identique au schéma du cours) ::

        resultats_pdf/
        ├── images/  page_003_image_94.png ...
        ├── textes/  page_001.txt, page_002.txt ...
        └── texte_complet.txt

    Limite : seules les images *intégrées* au PDF sont extraites, pas les
    dessins vectoriels.
    """
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF introuvable : {pdf_path.resolve()}")

    text_dir = output_dir / "textes"
    image_dir = output_dir / "images"
    text_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    # Repartir d'un dossier propre : évite les fichiers d'une extraction précédente.
    for old in list(text_dir.glob("page_*.txt")) + list(image_dir.glob("page_*")):
        old.unlink()

    result = ExtractionResult(pdf=pdf_path)
    full_text: list[str] = []

    with pymupdf.open(pdf_path) as document:
        result.pages = len(document)

        for page_number, page in enumerate(document, start=1):
            # ---- Texte ----
            text = page.get_text("text", sort=True)
            text_file = text_dir / f"page_{page_number:03d}.txt"
            text_file.write_text(text, encoding="utf-8")
            result.text_files.append(text_file)
            full_text.append(f"===== PAGE {page_number} =====\n\n{text}")
            if not text.strip():
                result.pages_without_text.append(page_number)

            # ---- Images intégrées ----
            seen: set[int] = set()
            for info in page.get_images(full=True):
                xref = info[0]
                if xref in seen:
                    continue
                seen.add(xref)
                try:
                    image = document.extract_image(xref)
                except Exception as error:  # image corrompue : on continue
                    print(f"Erreur d'extraction : page {page_number}, xref {xref} : {error}")
                    continue
                if not image:
                    continue
                if min(image["width"], image["height"]) < min_image_size:
                    continue
                image_file = image_dir / f"page_{page_number:03d}_image_{xref}.{image['ext']}"
                image_file.write_bytes(image["image"])
                result.image_files.append(image_file)

    result.full_text_file = output_dir / "texte_complet.txt"
    result.full_text_file.write_text("\n\n".join(full_text), encoding="utf-8")
    return result


def make_text_splitter(
    token_counter,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """Découpeur qui respecte les limites naturelles (paragraphes, lignes, mots).

    ``token_counter(texte) -> int`` doit compter les tokens **CLIP** : la taille
    d'un fragment est mesurée en tokens et non en caractères.
    """
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Le chevauchement doit être inférieur à la taille.")
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=token_counter,
        separators=["\n\n", "\n", " ", ""],
        strip_whitespace=True,
    )


def chunk_text(text: str, splitter: RecursiveCharacterTextSplitter) -> list[str]:
    """Découpe un texte en fragments non vides."""
    return [chunk for chunk in splitter.split_text(text) if chunk.strip()]


def page_number(path: str | Path) -> int:
    """``page_004_image_102.png`` -> 4 ; -1 si le nom ne contient pas de page."""
    import re

    match = re.search(r"page_(\d+)", Path(path).stem)
    return int(match.group(1)) if match else -1
