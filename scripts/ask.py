"""Étape 6 : interroger l'agent RAG multimodal (LLM open source via Ollama).

Prérequis : `ollama serve` lancé et un modèle avec tool-calling installé
(`ollama pull qwen2.5:7b`).

    python scripts/ask.py "Pourquoi le Transformer utilise-t-il l'attention multi-têtes ?"
    python scripts/ask.py "Explique cette figure" --image mon_schema.png
    python scripts/ask.py            # mode interactif
"""
import _bootstrap  # noqa: F401

import argparse

from rag_mm import config
from rag_mm.agent import ask, build_agent, build_llm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--image", help="image fournie à l'agent")
    parser.add_argument("--model", default=config.OLLAMA_MODEL)
    args = parser.parse_args()

    agent = build_agent(build_llm(args.model))

    if args.question:
        run = ask(agent, args.question, image=args.image)
        print("\nRÉPONSE FINALE :\n" + run.answer)
        return

    print("Mode interactif (Ctrl+C pour quitter). Pour joindre une image : question || chemin")
    while True:
        try:
            line = input("\nVous > ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not line:
            continue
        question, _, image = line.partition("||")
        run = ask(agent, question.strip(), image=image.strip() or None)
        print("\nRÉPONSE FINALE :\n" + run.answer)


if __name__ == "__main__":
    main()
