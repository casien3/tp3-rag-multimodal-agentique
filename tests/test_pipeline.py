"""Tests des étapes 1 à 4 : extraction, découpage, indexation, recherche."""

from __future__ import annotations

import pytest

from rag_mm import config, retrieval
from rag_mm.extraction import chunk_text, make_text_splitter, page_number
from rag_mm.vectorstore import compute_document_id, index_document


# ---- Étape 1 ---------------------------------------------------------------
def test_extraction_text_and_images(extraction):
    assert extraction.pages >= 10
    assert len(extraction.text_files) == extraction.pages
    assert extraction.pages_without_text == []
    assert len(extraction.image_files) >= 3  # figures 1 et 2 de l'article
    assert extraction.full_text_file.is_file()
    assert "Attention Is All You Need" in extraction.full_text_file.read_text(encoding="utf-8")
    assert all(f.name.startswith("page_") for f in extraction.image_files)


def test_page_number():
    assert page_number("page_004_image_102.png") == 4
    assert page_number("page_011.txt") == 11
    assert page_number("autre.png") == -1


def test_chunks_fit_clip_context(embedder):
    splitter = make_text_splitter(embedder.count_tokens)
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(text, splitter)
    assert len(chunks) > 1
    # Tous les fragments tiennent dans la limite de 77 tokens de CLIP.
    assert max(embedder.count_tokens(c) for c in chunks) <= config.CHUNK_SIZE
    with pytest.raises(ValueError):
        make_text_splitter(embedder.count_tokens, chunk_size=10, chunk_overlap=10)


# ---- Étapes 2 et 3 ---------------------------------------------------------
def test_vectors_are_normalized(embedder):
    v = embedder.encode_texts(["multi-head attention"])[0]
    assert len(v) == 512
    assert abs(sum(x * x for x in v) - 1.0) < 1e-6


def test_document_id_is_sha256_prefix(pdf_path):
    doc_id = compute_document_id(pdf_path)
    assert len(doc_id) == 24 and int(doc_id, 16) >= 0
    assert doc_id == compute_document_id(pdf_path)  # déterministe


def test_index_has_texts_images_and_metadata(indexed, collection):
    assert indexed.text_chunks > 50
    assert indexed.images >= 3
    assert collection.count() == indexed.text_chunks + indexed.images

    texts = collection.get(where={"type": "texte"}, limit=1, include=["metadatas"])
    meta = texts["metadatas"][0]
    assert {"type", "page", "source", "document_id", "pdf"} <= set(meta)

    images = collection.get(where={"type": "image"}, include=["metadatas"])
    for meta in images["metadatas"]:
        assert meta["page"] >= 1
        assert meta["source"].endswith((".png", ".jpg", ".jpeg"))


def test_reindexing_does_not_duplicate(indexed, extraction, collection, embedder):
    before = collection.count()
    index_document(extraction, collection, embedder)
    assert collection.count() == before


# ---- Étape 4 ---------------------------------------------------------------
def test_text_query_returns_relevant_text(indexed):
    hits = retrieval.search(text="multi-head attention", type_resultat="texte", k=3)
    assert len(hits) == 3
    assert all(h.type == "texte" for h in hits)
    assert hits[0].score >= hits[-1].score  # trié par similarité décroissante
    assert "attention" in hits[0].content.lower()


def test_image_query_finds_itself(indexed, extraction):
    query = extraction.image_files[0]
    hits = retrieval.search(image=query, k=3)
    assert hits[0].type == "image"
    assert hits[0].score == pytest.approx(1.0, abs=1e-3)
    assert hits[0].path.endswith(query.name)


def test_type_filter_and_k(indexed):
    images = retrieval.search(text="architecture", type_resultat="image", k=10)
    assert images and all(h.type == "image" for h in images)
    assert len(retrieval.search(text="attention", k=2)) == 2


def test_search_validation(indexed):
    with pytest.raises(ValueError):
        retrieval.search()
    with pytest.raises(ValueError):
        retrieval.search(text="a", image="b.png")
    with pytest.raises(ValueError):
        retrieval.search(text="a", k=0)
    with pytest.raises(ValueError):
        retrieval.search(text="a", type_resultat="audio")
    with pytest.raises(FileNotFoundError):
        retrieval.search(image="/n/existe/pas.png")
