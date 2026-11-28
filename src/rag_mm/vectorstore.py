"""Étape 3 — Indexation et stockage dans ChromaDB."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import chromadb

from . import config
from .embeddings import ClipEmbedder, get_embedder
from .extraction import ExtractionResult, chunk_text, make_text_splitter, page_number

BATCH_SIZE = 64


def get_collection(
    path: str | Path = config.CHROMA_DIR,
    name: str = config.COLLECTION_NAME,
) -> chromadb.Collection:
    """Ouvre (ou crée) la collection persistante, distance cosinus.

    ``embedding_function=None`` : les embeddings sont calculés par CLIP,
    pas par ChromaDB.
    """
    client = chromadb.PersistentClient(path=str(path))
    return client.get_or_create_collection(
        name=name,
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )


def compute_document_id(pdf_path: str | Path) -> str:
    """Identifiant lié au *contenu* du PDF (SHA-256 tronqué à 24 caractères).

    Si le PDF change, l'identifiant change ; s'il est identique, la
    réindexation remplace proprement les anciens éléments.
    """
    digest = hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()
    return digest[:24]


@dataclass
class IndexReport:
    document_id: str
    text_chunks: int
    images: int
    total_in_collection: int


def index_document(
    extraction: ExtractionResult,
    collection: chromadb.Collection | None = None,
    embedder: ClipEmbedder | None = None,
) -> IndexReport:
    """Indexe textes (fragments) et images avec leurs métadonnées.

    Métadonnées stockées :
      - ``type``        : "texte" ou "image"
      - ``page``        : numéro de page (1-indexé)
      - ``source``      : chemin du fichier texte / de l'image (relatif au dépôt)
      - ``document_id`` : SHA-256 du PDF, ``pdf`` : nom du fichier
      - ``fragment``    : rang du fragment dans la page (textes)
    """
    collection = collection or get_collection()
    embedder = embedder or get_embedder()

    document_id = compute_document_id(extraction.pdf)
    pdf_name = extraction.pdf.name

    # Réindexation : supprimer l'ancienne version de ce document.
    collection.delete(where={"document_id": document_id})

    splitter = make_text_splitter(embedder.count_tokens)

    # ---- Textes ----
    ids, documents, metadatas = [], [], []
    for text_file in sorted(extraction.text_files):
        page = page_number(text_file)
        text = text_file.read_text(encoding="utf-8")
        for index, chunk in enumerate(chunk_text(text, splitter)):
            ids.append(f"{document_id}:texte:{page}:{index}")
            documents.append(chunk)
            metadatas.append(
                {
                    "type": "texte",
                    "document_id": document_id,
                    "pdf": pdf_name,
                    "page": page,
                    "fragment": index,
                    "source": config.to_portable_path(text_file),
                }
            )

    for start in range(0, len(documents), BATCH_SIZE):
        end = start + BATCH_SIZE
        batch = documents[start:end]
        collection.upsert(
            ids=ids[start:end],
            documents=batch,
            metadatas=metadatas[start:end],
            embeddings=embedder.encode_texts(batch),
        )

    # ---- Images ----
    indexed_images = 0
    for image_file in sorted(extraction.image_files):
        try:
            vector = embedder.encode_image(image_file)
        except Exception as error:
            print(f"Image ignorée : {image_file.name} — {error}")
            continue
        collection.upsert(
            ids=[f"{document_id}:image:{image_file.name}"],
            embeddings=[vector],
            documents=[f"Image extraite du PDF : {image_file.name}"],
            metadatas=[
                {
                    "type": "image",
                    "document_id": document_id,
                    "pdf": pdf_name,
                    "page": page_number(image_file),
                    "source": config.to_portable_path(image_file),
                }
            ],
        )
        indexed_images += 1

    return IndexReport(
        document_id=document_id,
        text_chunks=len(documents),
        images=indexed_images,
        total_in_collection=collection.count(),
    )
