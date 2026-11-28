"""Fixtures de test.

Les tests n'ont besoin ni des poids CLIP (téléchargement), ni d'un LLM (Ollama) :
on les remplace par un embedder factice déterministe et un LLM scripté. Ils
valident la *plomberie* du projet (extraction, index, recherche, outil, graphe).
La qualité sémantique réelle se vérifie avec CLIP via scripts/run_tests.py.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from pathlib import Path

import pytest

from rag_mm import config

DIM = 512


class FakeEmbedder:
    """Même interface que ClipEmbedder ; vecteurs normalisés déterministes."""

    device = "cpu"

    def count_tokens(self, text: str) -> int:
        from open_clip.tokenizer import SimpleTokenizer

        if not hasattr(self, "_bpe"):
            self._bpe = SimpleTokenizer()
        return len(self._bpe.encode(text))

    @staticmethod
    def _unit(vector: list[float]) -> list[float]:
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def encode_texts(self, texts):
        vectors = []
        for text in texts:
            v = [0.0] * DIM
            for word in re.findall(r"\w+", text.lower()):
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
            vectors.append(self._unit(v))
        return vectors

    def encode_image(self, path):
        seed = int(hashlib.sha256(Path(path).read_bytes()).hexdigest(), 16)
        rng = random.Random(seed)
        return self._unit([rng.gauss(0, 1) for _ in range(DIM)])


@pytest.fixture(scope="session")
def pdf_path() -> Path:
    assert config.DEFAULT_PDF.is_file(), "PDF de démonstration manquant dans data/pdfs/"
    return config.DEFAULT_PDF


@pytest.fixture()
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture()
def extraction(tmp_path, pdf_path):
    from rag_mm.extraction import extract_pdf

    return extract_pdf(pdf_path, tmp_path / "resultats_pdf")


@pytest.fixture()
def collection(tmp_path):
    from rag_mm.vectorstore import get_collection

    return get_collection(tmp_path / "chroma", "test_collection")


@pytest.fixture()
def indexed(extraction, collection, embedder, monkeypatch):
    """Base indexée + retrieval/outil branchés sur l'embedder factice."""
    from rag_mm import retrieval
    from rag_mm.vectorstore import index_document

    report = index_document(extraction, collection, embedder)
    monkeypatch.setattr(retrieval, "get_collection", lambda *a, **k: collection)
    monkeypatch.setattr(retrieval, "get_embedder", lambda: embedder)
    return report
