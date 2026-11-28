"""Étape 4 : recherche multimodale (texte ou image) dans la base.

    python scripts/search.py "scaled dot-product attention" --type text -k 3
    python scripts/search.py "transformer architecture" --type image
    python scripts/search.py --image resultats_pdf/images/page_003_image_11.png
"""
import _bootstrap  # noqa: F401

import argparse

from rag_mm.retrieval import print_hits, search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("query", nargs="?", help="requête texte")
    parser.add_argument("--image", help="chemin d'une image-requête")
    parser.add_argument("--type", choices=["all", "text", "image"], default="all")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    kind = {"all": None, "text": "texte", "image": "image"}[args.type]
    hits = search(text=args.query, image=args.image, type_resultat=kind, k=args.k)
    print_hits(hits)


if __name__ == "__main__":
    main()
