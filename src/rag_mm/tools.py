"""Étape 5 — Le retriever multimodal exposé comme outil (tool) d'agent."""

from __future__ import annotations

import json
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from . import retrieval


class RetrieverInput(BaseModel):
    """Schéma des arguments : ces descriptions sont lues par le LLM."""

    query: Optional[str] = Field(
        default=None,
        description=(
            "Requête textuelle, de préférence en ANGLAIS (le PDF est en anglais "
            "et CLIP est surtout entraîné sur l'anglais). Mots-clés ou phrase "
            "courte, ex. 'multi-head attention', 'sinusoidal positional encoding'. "
            "Laisser vide si on cherche à partir d'une image."
        ),
    )
    image_path: Optional[str] = Field(
        default=None,
        description=(
            "Chemin d'une image fournie par l'utilisateur, pour retrouver les "
            "passages ou figures du document qui lui ressemblent. "
            "Ne pas renseigner en même temps que 'query'."
        ),
    )
    content_type: Literal["all", "text", "image"] = Field(
        default="all",
        description=(
            "'text' : passages de texte uniquement (questions de fond, chiffres, "
            "définitions). 'image' : figures/schémas uniquement. "
            "'all' : les deux mélangés."
        ),
    )
    k: int = Field(default=5, ge=1, le=15, description="Nombre de résultats (1 à 15).")


_TYPE_MAP = {"all": None, "text": "texte", "image": "image"}


@tool("retriever_tool", args_schema=RetrieverInput, response_format="content_and_artifact")
def retriever_tool(
    query: Optional[str] = None,
    image_path: Optional[str] = None,
    content_type: str = "all",
    k: int = 5,
):
    """Recherche sémantique multimodale dans le document PDF indexé (article
    scientifique « Attention Is All You Need »).

    À utiliser pour TOUTE question portant sur le contenu du document :
    explications, méthodes, architecture, hyper-paramètres, résultats chiffrés
    (BLEU...), ou pour retrouver une figure / un schéma.
    La recherche est vectorielle (CLIP) : elle accepte soit un texte, soit une
    image, et renvoie les passages ou figures les plus proches avec leur page et
    leur score de similarité cosinus.
    Si un résultat est peu pertinent, reformuler la requête et rappeler l'outil.
    """
    if bool(query) == bool(image_path):
        message = "Erreur : fournir exactement un des deux arguments, 'query' ou 'image_path'."
        return message, []
    try:
        hits = retrieval.search(
            text=query,
            image=image_path,
            type_resultat=_TYPE_MAP[content_type],
            k=k,
        )
    except Exception as error:  # l'erreur est renvoyée au LLM, qui peut corriger
        return f"Erreur de recherche : {error}", []

    if not hits:
        return "Aucun résultat.", []

    lines = []
    for hit in hits:
        if hit.type == "texte":
            lines.append(
                f"[{hit.rank}] TEXTE | page {hit.page} | score {hit.score:.2f}\n{hit.content}"
            )
        else:
            lines.append(
                f"[{hit.rank}] IMAGE | page {hit.page} | score {hit.score:.2f} | "
                f"fichier {hit.path} (figure du PDF ; contenu non lisible par le texte)"
            )
    content = "\n\n".join(lines)
    artifact = [hit.to_dict() for hit in hits]  # conservé pour l'affichage, hors LLM
    return content, artifact


def tool_schema_json() -> str:
    """Schéma JSON de l'outil tel que vu par le LLM (utile pour la documentation)."""
    return json.dumps(retriever_tool.tool_call_schema.model_json_schema(), indent=2, ensure_ascii=False)
