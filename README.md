# Guide de la Tunisie : assistant documentaire RAG

Mini-projet *Prompt Engineering & Agentic IA* (5ème année GI DS).
Application de question-réponse fondée sur le **Retrieval-Augmented Generation** : l'utilisateur pose une question sur Tunis, Sousse ou Hammamet, le système retrouve les passages pertinents du corpus et génère une réponse **avec ses sources** (document et page).

## Corpus (`corpus/`)
3 articles Wikivoyage (licence CC BY-SA 4.0) en PDF à texte extractible, 32 pages au total :

| Fichier | Ville | Pages | Source |
|---|---|---|---|
| `Tunis.pdf` | Tunis | 18 | https://en.wikivoyage.org/wiki/Tunis |
| `Sousse.pdf` | Sousse | 9 | https://en.wikivoyage.org/wiki/Sousse |
| `Hammamet.pdf` | Hammamet | 5 | https://en.wikivoyage.org/wiki/Hammamet |

## Pipeline RAG
| Étape | Fichier | Fonction |
|---|---|---|
| 1 Loading | `src/loader.py` | `load_documents()` |
| 2 Parsing & preprocessing | `src/loader.py` | `clean_text()`, `load_clean_pages()` |
| 3 Chunking & metadata | `src/chunking.py` | `make_chunks()` (500 caractères, chevauchement 80) |
| 4 Embeddings | `src/embeddings.py` | `embed()` |
| 5 Indexing & storage | `src/vectorstore.py` | `build_index()` |
| 6 Retrieval Top-k | `src/retrieval.py` | `retrieve()` (Top-6, distance cosinus) |
| 7 Context augmentation | `src/generation.py` | `build_prompt()` |
| 8 Answer generation | `src/generation.py` | `generate()`, `answer_question()` |

`python build_index.py` construit l'index et affiche le nombre de pages, de chunks et de vecteurs.

## Choix techniques
| Besoin | Choix | Pourquoi |
|---|---|---|
| Parsing | PyMuPDF | rapide, texte propre et numéro de page |
| Chunking | LangChain `RecursiveCharacterTextSplitter` (500 / 80) | coupe sur paragraphes puis phrases ; 500 caractères tiennent dans la fenêtre du modèle d'embedding |
| Embeddings | fastembed, `paraphrase-multilingual-MiniLM-L12-v2` (384 dim.) | multilingue (guide en anglais, questions en français), léger, sans clé |
| Vector store | ChromaDB persistant, distance cosinus | simple, stocke les métadonnées (ville, page) |
| LLM | Groq `openai/gpt-oss-120b` (temperature 0) | rapide, gratuit |
| Interface | Streamlit | chat, mode diagnostic, historique |

## Fonctionnalités
- Question → réponse + sources (ville, page).
- **Mode diagnostic** (barre latérale) : chunks Top-k avec fichier, page, numéro de chunk et distance cosinus.
- **Information insuffisante** : si aucun chunk n'est assez proche (distance > 0,65) le LLM n'est pas appelé ; sinon le prompt impose de refuser quand le contexte ne contient pas la réponse.
- Historique des questions/réponses conservé pendant la session.

## Installation et lancement
Python 3.10+.
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # puis renseigner GROQ_API_KEY (clé gratuite sur console.groq.com)
python build_index.py       # facultatif : l'index est aussi construit au premier lancement
streamlit run app.py        # http://localhost:8501
```
Aucune clé n'est dans le dépôt (`.env` est ignoré par git).

## Exemples de questions
- « Combien coûte le bus entre Tunis et l'aéroport ? »
- « What can I visit in the medina of Sousse? »
- « Quelles plages à Hammamet ? »
- Hors corpus : « Quelle est la capitale de l'Australie ? » → information insuffisante.

## Limites
- Le guide est en anglais ; les questions en français fonctionnent grâce à l'embedding multilingue, mais la recherche est un peu moins précise.
- L'API Groq gratuite limite le nombre de requêtes par jour et par minute.
