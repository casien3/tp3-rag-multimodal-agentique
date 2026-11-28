"""Étapes 1 à 3 : extraire le PDF, calculer les embeddings CLIP, indexer dans ChromaDB.

    python scripts/ingest.py
    python scripts/ingest.py --pdf data/pdfs/autre.pdf
"""
import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from rag_mm import config
from rag_mm.extraction import extract_pdf
from rag_mm.vectorstore import get_collection, index_document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--pdf", type=Path, default=config.DEFAULT_PDF)
    args = parser.parse_args()

    print(f"[1/3] Extraction de {args.pdf.name} ...")
    extraction = extract_pdf(args.pdf)
    print(f"      {extraction.pages} pages, {len(extraction.image_files)} images")
    if extraction.pages_without_text:
        print("      Pages sans texte (scan ? OCR nécessaire) :", extraction.pages_without_text)

    print("[2/3] Chargement de CLIP (le premier lancement télécharge les poids) ...")
    from rag_mm.embeddings import get_embedder

    embedder = get_embedder()
    print(f"      {embedder.model_name} / {embedder.pretrained} sur {embedder.device}")

    print("[3/3] Indexation dans ChromaDB ...")
    report = index_document(extraction, get_collection(), embedder)
    print(f"      document_id : {report.document_id}")
    print(f"      {report.text_chunks} fragments de texte, {report.images} images indexés")
    print(f"      total dans la collection : {report.total_in_collection}")


if __name__ == "__main__":
    main()
