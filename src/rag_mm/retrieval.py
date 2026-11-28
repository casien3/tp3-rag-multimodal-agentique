"""Étape 4 — Recherche multimodale par similarité cosinus (requête texte OU image)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb

from . import config
from .embeddings import ClipEmbedder, get_embedder
from .vectorstore import get_collection


@dataclass
class Hit:
    rank: int
    type: str  # "texte" | "image"
    pdf: str
    page: int
    score: float  # similarité cosinus = 1 - distance
    content: str  # fragment de texte, ou description technique d'une image
    path: str  # chemin (relatif au dépôt) du fichier source

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "type": self.type,
            "pdf": self.pdf,
            "page": self.page,
            "score": round(self.score, 3),
            "content": self.content,
            "path": self.path,
        }


def search(
    text: str | None = None,
    image: str | Path | None = None,
    type_resultat: str | None = None,
    k: int = 5,
    collection: chromadb.Collection | None = None,
    embedder: ClipEmbedder | None = None,
) -> list[Hit]:
    """Retourne les ``k`` éléments les plus proches de la requête.

    - ``text`` **ou** ``image`` (exactement un des deux) : la requête est
      encodée par CLIP puis comparée aux vecteurs de la base (cosinus).
    - ``type_resultat`` : ``None`` (tout), ``"texte"`` ou ``"image"``.

    Les similarités texte→image (~0.2-0.35) sont structurellement plus faibles
    que texte→texte (~0.6-0.8) : c'est normal avec CLIP. Pour comparer des
    images, filtrer avec ``type_resultat="image"``.
    """
    if (text is None) == (image is None):
        raise ValueError("Fournissez soit un texte, soit une image (pas les deux).")
    if type_resultat not in (None, "texte", "image"):
        raise ValueError("type_resultat doit être None, 'texte' ou 'image'.")
    if k < 1:
        raise ValueError("k doit être >= 1.")

    collection = collection or get_collection()
    embedder = embedder or get_embedder()

    total = collection.count()
    if total == 0:
        raise ValueError("La collection est vide : lancez d'abord scripts/ingest.py.")

    if text is not None:
        if not text.strip():
            raise ValueError("Le texte de la requête est vide.")
        vector = embedder.encode_texts([text])[0]
    else:
        image = Path(image)
        if not image.is_file():
            raise FileNotFoundError(f"Image de requête introuvable : {image}")
        vector = embedder.encode_image(image)

    options = {"where": {"type": type_resultat}} if type_resultat else {}
    raw = collection.query(
        query_embeddings=[vector],
        n_results=min(k, total),
        include=["documents", "metadatas", "distances"],
        **options,
    )

    hits = []
    for rank, (doc, meta, dist) in enumerate(
        zip(raw["documents"][0], raw["metadatas"][0], raw["distances"][0]), start=1
    ):
        hits.append(
            Hit(
                rank=rank,
                type=meta["type"],
                pdf=meta["pdf"],
                page=meta["page"],
                score=1 - dist,
                content=doc,
                path=meta["source"],
            )
        )
    return hits


def print_hits(hits: list[Hit], show_images: bool = False) -> None:
    """Affiche les résultats (console ou notebook).

    ``show_images=True`` affiche des aperçus d'images dans un notebook Jupyter.
    """
    if not hits:
        print("Aucun résultat.")
        return
    for hit in hits:
        print(
            f"\n{hit.rank}. {hit.type.upper()} | {hit.pdf} | page {hit.page} "
            f"| similarité cosinus : {hit.score:.3f}"
        )
        if hit.type == "image":
            print(f"   fichier : {hit.path}")
            if show_images:
                show_image(hit)
        else:
            print(f"   {hit.content}")


def show_image(hit: Hit, max_size: tuple[int, int] = (600, 450)) -> None:
    """Aperçu d'une image résultat (notebook Jupyter)."""
    from PIL import Image

    file = config.from_portable_path(hit.path)
    if not file.is_file():
        print("   (fichier image introuvable)")
        return
    from IPython.display import display

    with Image.open(file) as image:
        preview = image.convert("RGB")
        preview.thumbnail(max_size)
        display(preview)
