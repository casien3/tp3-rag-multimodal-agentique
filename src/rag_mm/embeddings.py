"""Étape 2 — Embeddings multimodaux CLIP dans un espace latent commun."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image

from . import config


class ClipEmbedder:
    """Encode texte et images dans le même espace vectoriel (512 dim. pour ViT-B-32).

    Tous les vecteurs sont **normalisés (norme L2 = 1)** : le produit scalaire
    de deux vecteurs est alors égal à leur similarité cosinus.
    """

    def __init__(
        self,
        model_name: str = config.CLIP_MODEL_NAME,
        pretrained: str = config.CLIP_PRETRAINED,
        device: str | None = None,
    ) -> None:
        import open_clip

        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    # -- utilitaires --------------------------------------------------------
    def count_tokens(self, text: str) -> int:
        """Nombre de tokens BPE CLIP d'un texte (sans tokens spéciaux)."""
        from open_clip.tokenizer import SimpleTokenizer

        if not hasattr(self, "_bpe"):
            self._bpe = SimpleTokenizer()
        return len(self._bpe.encode(text))

    @staticmethod
    def _normalize(vectors: torch.Tensor) -> torch.Tensor:
        return vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    # -- encodage -----------------------------------------------------------
    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode un lot de textes (tronqués à 77 tokens par le tokenizer)."""
        tokens = self.tokenizer(texts).to(self.device)
        vectors = self.model.encode_text(tokens).float()
        return self._normalize(vectors).cpu().tolist()

    @torch.inference_mode()
    def encode_image(self, path: str | Path) -> list[float]:
        """Encode une image (chemin de fichier) en un vecteur normalisé."""
        with Image.open(path) as image:
            tensor = self.preprocess(image.convert("RGB"))
        tensor = tensor.unsqueeze(0).to(self.device)
        vector = self.model.encode_image(tensor).float()
        return self._normalize(vector).cpu().tolist()[0]


@lru_cache(maxsize=1)
def get_embedder() -> ClipEmbedder:
    """Charge CLIP une seule fois par processus."""
    return ClipEmbedder()
