# TP 3 – RAG Multimodal Agentique — *Attention Is All You Need*

Application **RAG multimodale** (texte + images) et **agentique** : un agent ReAct construit avec **LangGraph** décide seul quand interroger un document PDF indexé avec **CLIP** et **ChromaDB**, puis rédige une réponse sourcée avec un **LLM open source** servi par **Ollama**.

- **Présentation** : extraction, indexation et interrogation autonome du texte et des figures d'un PDF.
- **Problématique** : comment répondre de façon fiable et sourcée à des questions portant sur le texte *et* les figures d'un document, y compris à partir d'une image ?
- **Plan** : voir les 7 étapes ci-dessous.

## Architecture

```mermaid
flowchart LR
    PDF[/"PDF<br/>Attention Is All You Need"/] --> EXT["1. Extraction<br/>PyMuPDF"]
    EXT -->|textes → chunks| CLIPT["2. CLIP<br/>text encoder"]
    EXT -->|images| CLIPI["2. CLIP<br/>image encoder"]
    CLIPT --> DB[("3. ChromaDB<br/>cosinus + métadonnées")]
    CLIPI --> DB
    DB --> RET["4. search()<br/>texte OU image"]
    RET --> TOOL["5. retriever_tool"]
    subgraph AGENT["6. Agent = MIND + BODY (LangGraph)"]
        MIND["MIND<br/>LLM (Ollama)"] -- "Action" --> BODY["BODY<br/>outil"]
        BODY -- "Observation" --> MIND
    end
    TOOL --- BODY
    USER(["Utilisateur<br/>texte et/ou image"]) --> MIND
    MIND --> ANS(["Réponse sourcée<br/>(pages, figures)"])
```

## Structure du dépôt

```
rag-multimodal-agentique/
├── data/pdfs/attention_is_all_you_need.pdf   # source documentaire
├── src/rag_mm/
│   ├── config.py        # chemins, modèle CLIP, LLM (variables d'environnement)
│   ├── extraction.py    # Étape 1 : texte (par page) + images, découpage en chunks
│   ├── embeddings.py    # Étape 2 : CLIP ViT-B-32 (open_clip), vecteurs normalisés
│   ├── vectorstore.py   # Étape 3 : ChromaDB, SHA-256, métadonnées, réindexation
│   ├── retrieval.py     # Étape 4 : recherche cosinus texte/image, top-k
│   ├── tools.py         # Étape 5 : retriever_tool (schéma + description pour le LLM)
│   └── agent.py         # Étape 6 : graphe ReAct LangGraph (MIND / BODY)
├── scripts/
│   ├── ingest.py        # étapes 1-3 en une commande
│   ├── search.py        # étape 4 en ligne de commande
│   ├── ask.py           # étape 6 : poser une question à l'agent
│   └── run_tests.py     # étape 7 : scénarios de validation + rapport
├── notebooks/rag_multimodal_agentique.ipynb  # démonstration pas à pas
├── tests/               # tests unitaires (pytest)
└── reports/             # rapport de l'étape 7 (généré)
```

## Installation

Python ≥ 3.10.

```bash
# avec uv (recommandé)
uv venv
.venv\Scripts\activate          # Windows  (Linux/macOS : source .venv/bin/activate)
uv pip install -e ".[dev]"

# ou avec pip
python -m venv .venv && .venv\Scripts\activate
pip install -e ".[dev]"
```

LLM local (étapes 6-7) :

```bash
ollama pull qwen2.5:7b      # un modèle avec tool-calling (llama3.1 convient aussi)
ollama serve
```

Variables optionnelles : `OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `CLIP_MODEL_NAME`, `CLIP_PRETRAINED`, `RAG_COLLECTION` (voir `src/rag_mm/config.py`).

## Utilisation

```bash
# 1) Extraire, vectoriser et indexer le PDF (étapes 1 à 3)
python scripts/ingest.py

# 2) Recherche multimodale (étape 4)
python scripts/search.py "scaled dot-product attention" --type text -k 3
python scripts/search.py "transformer architecture diagram" --type image
python scripts/search.py --image resultats_pdf/images/page_003_image_11.png

# 3) Agent ReAct (étape 6)
python scripts/ask.py "Pourquoi le Transformer utilise-t-il une attention multi-têtes ?"
python scripts/ask.py "Explique cette figure avec le texte du document" --image resultats_pdf/images/page_003_image_11.png

# 4) Validation (étape 7) -> reports/test_report.md
python scripts/run_tests.py
```

Le premier `ingest.py` télécharge les poids CLIP (~600 Mo).

## Les 7 étapes

| # | Étape | Fichier | Points clés |
|---|---|---|---|
| 1 | Extraction | `extraction.py` | `page.get_text(sort=True)` → un fichier par page + `texte_complet.txt` ; images intégrées sauvegardées (`page_003_image_11.png`). |
| 2 | Embeddings | `embeddings.py` | CLIP `ViT-B-32` / `laion2b_s34b_b79k` (open_clip), espace commun de 512 dimensions, **normalisation L2** → produit scalaire = cosinus. |
| 3 | Indexation | `vectorstore.py` | ChromaDB persistant (`hnsw:space=cosine`), `document_id` = **SHA-256** du PDF, suppression de l'ancienne version avant réindexation, métadonnées `type`, `page`, `source`. |
| 4 | Retrieval | `retrieval.py` | `search(text=… ou image=…, type_resultat, k)` → `Hit` (rang, page, similarité cosinus, contenu, chemin). |
| 5 | Outil | `tools.py` | `retriever_tool` : schéma Pydantic décrit (`query`, `image_path`, `content_type`, `k`) + docstring qui explique quand l'utiliser. |
| 6 | Agent | `agent.py` | `StateGraph` : nœud **mind** (LLM + outils liés) ⇄ nœud **body** (`ToolNode`), arête conditionnelle `tools_condition`, graphe compilé. |
| 7 | Tests | `tests/`, `scripts/run_tests.py` | Tests unitaires + 8 scénarios (texte, chiffres, figure, requête composée, image, hybride, information absente, salutation). |

### Choix de conception

- **Découpage en 60 tokens (chevauchement 10)**, mesuré avec le tokenizer CLIP : CLIP accepte au plus 77 tokens. Le `RecursiveCharacterTextSplitter` respecte paragraphes, lignes et mots, et conserve le texte d'origine (casse et ponctuation).
- **Chemins relatifs** dans les métadonnées : la base reste utilisable sur une autre machine.
- **Cycle ReAct explicite** (et non `create_agent`) pour montrer le cerveau (MIND) et le corps (BODY) du schéma du cours.
- **Image en entrée** : le chemin est transmis à l'outil (`image_path`), qui encode l'image avec CLIP. Le LLM de texte ne « voit » pas l'image : il s'appuie sur les passages et figures retrouvés.

### Limites connues

- Seules les images **intégrées** au PDF sont extraites (pas les dessins vectoriels).
- Les scores CLIP texte→image (~0.2–0.35) sont plus bas que texte→texte (~0.6–0.8) : normal, ce ne sont pas des scores de même nature.
- Le LLM ne lit pas le contenu des figures. Piste : décrire les images avec un modèle de vision (`qwen2.5vl`) et indexer ces descriptions.
- CLIP est surtout entraîné sur l'anglais : l'agent est instruit d'écrire ses requêtes en anglais.

## Tests

```bash
pytest -q
```

Les tests utilisent un embedder factice et un LLM scripté : ils ne nécessitent ni les poids CLIP ni Ollama, et valident l'extraction, le découpage, l'indexation (SHA-256, absence de doublons), la recherche (texte, image, filtres, erreurs), l'outil et le cycle ReAct. La qualité sémantique réelle se mesure avec `scripts/run_tests.py`.

## Références

- Vaswani et al., *Attention Is All You Need*, 2017.
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021.
- Support de cours : *RAG Multi Modal Agentique*, Pr. Mohamed Youssfi (ENSET Mohammedia).

## Étudiant

Mohamed Alami Hassani


## Démonstration

[Ouvrir le notebook de démonstration](./notebooks/rag_multimodal_agentique.ipynb)

1. Extraire le contenu du PDF fourni. L’extraction vérifiée a produit **14 fichiers de texte et 3 images**.
2. Effectuer une recherche avec une question sur l’attention, puis une recherche à partir d’une image. Comparer les résultats et les pages sources.
3. Poser une question à l’agent LangGraph et repérer l’appel de l’outil de recherche, les extraits retournés et les références citées dans la réponse.

Les **17 tests automatisés** ont réussi avec des modèles de test. La démonstration avec les modèles réels utilise CLIP et Ollama.
