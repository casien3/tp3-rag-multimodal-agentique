"""Étape 7 : scénarios de validation de l'agent + rapport de trace.

Exécute des requêtes multimodales (texte, image, hybride), vérifie le
comportement attendu (l'outil est-il appelé ? avec quel type de contenu ?) et
écrit un rapport Markdown dans reports/test_report.md.

    python scripts/run_tests.py
    python scripts/run_tests.py --model llama3.1
"""
import _bootstrap  # noqa: F401

import argparse
from datetime import datetime

from rag_mm import config
from rag_mm.agent import ask, build_agent, build_llm


def find_figure(page: int):
    files = sorted(config.IMAGE_DIR.glob(f"page_{page:03d}_image_*"))
    return files[0] if files else None


def scenarios():
    fig = find_figure(3)  # figure 1 du papier : architecture du Transformer
    return [
        {
            "nom": "1. Question textuelle simple",
            "question": "Quelle est la contribution principale du Transformer ?",
            "attendu": "outil appelé, content_type=text, réponse sourcée",
            "check": lambda r: r.used_tool,
        },
        {
            "nom": "2. Détails chiffrés",
            "question": "Pour le modèle de base, combien de couches d'encodeur et de décodeur, "
                        "quelles valeurs de d_model, d_ff et nombre de têtes d'attention ?",
            "attendu": "réponse avec 6 couches, d_model=512, d_ff=2048, 8 têtes",
            "check": lambda r: r.used_tool and "512" in r.answer,
        },
        {
            "nom": "3. Recherche d'une figure (texte -> image)",
            "question": "Retrouve le schéma de l'architecture du Transformer et explique-le.",
            "attendu": "outil appelé avec content_type=image",
            "check": lambda r: any(c["args"].get("content_type") == "image" for c in r.tool_calls),
        },
        {
            "nom": "4. Requête composée (plusieurs recherches)",
            "question": "Compare le rôle de l'attention multi-têtes et celui de l'encodage "
                        "positionnel. Recherche chaque notion séparément.",
            "attendu": "au moins 2 appels d'outil",
            "check": lambda r: len(r.tool_calls) >= 2,
        },
        {
            "nom": "5. Requête par image (image -> texte et image)",
            "question": "À quoi correspond cette figure dans le document ? Explique-la avec le texte.",
            "image": fig,
            "attendu": "appel avec image_path (puis éventuellement recherche texte)",
            "check": lambda r: any(c["args"].get("image_path") for c in r.tool_calls),
            "skip": fig is None,
        },
        {
            "nom": "6. Hybride : image + texte",
            "question": "Identifie cette figure, retrouve les figures similaires, puis "
                        "explique le fonctionnement de l'attention multi-têtes avec le texte.",
            "image": find_figure(4),
            "attendu": "appel image puis appel texte (recherche hybride)",
            "check": lambda r: len(r.tool_calls) >= 2
            and any(c["args"].get("image_path") for c in r.tool_calls)
            and any(c["args"].get("query") for c in r.tool_calls),
            "skip": find_figure(4) is None,
        },
        {
            "nom": "7. Information absente",
            "question": "Quelle précision GPT-4 obtient-il sur MMLU selon cet article ?",
            "attendu": "l'agent dit que l'information n'est pas dans le document",
            "check": lambda r: any(w in r.answer.lower() for w in ("pas", "aucun", "n'est", "absent")),
        },
        {
            "nom": "8. Salutation (pas d'outil)",
            "question": "Bonjour !",
            "attendu": "réponse directe, aucun appel d'outil",
            "check": lambda r: not r.used_tool,
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", default=config.OLLAMA_MODEL)
    args = parser.parse_args()

    agent = build_agent(build_llm(args.model))
    lines = [
        "# Rapport de tests de l'agent RAG multimodal",
        f"\n- Date : {datetime.now():%Y-%m-%d %H:%M}",
        f"- LLM : `{args.model}` (Ollama) — CLIP `{config.CLIP_MODEL_NAME}/{config.CLIP_PRETRAINED}`\n",
        "| Scénario | Appels d'outil | Attendu | Résultat |",
        "|---|---|---|---|",
    ]
    details = []

    for sc in scenarios():
        if sc.get("skip"):
            lines.append(f"| {sc['nom']} | - | {sc['attendu']} | ⏭ ignoré (image absente : lancez ingest.py) |")
            continue
        run = ask(agent, sc["question"], image=sc.get("image"), verbose=True)
        ok = bool(sc["check"](run))
        calls = "; ".join(f"{c['args']}" for c in run.tool_calls) or "aucun"
        lines.append(f"| {sc['nom']} | {len(run.tool_calls)} | {sc['attendu']} | {'✅' if ok else '❌'} |")
        details.append(
            f"\n## {sc['nom']}\n\n**Question** : {sc['question']}"
            + (f"\n\n**Image** : `{sc['image'].name}`" if sc.get("image") else "")
            + f"\n\n**Appels d'outil** : {calls}\n\n**Réponse** :\n\n{run.answer}\n"
        )

    out = config.ROOT_DIR / "reports" / "test_report.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines + details), encoding="utf-8")
    print(f"\nRapport écrit dans {out}")


if __name__ == "__main__":
    main()
