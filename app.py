"""Interface Streamlit : question -> réponse + sources, mode diagnostic, historique de session."""
import streamlit as st

from src.config import EMBED_MODEL, LLM_MODEL, TOP_K
from src.generation import answer_question
from src.vectorstore import ensure_index, get_collection

st.set_page_config(page_title="Guide Tunisie – RAG", page_icon="📚", layout="wide")
st.title("📚 Guide de la Tunisie : assistant RAG")
st.caption(f"Corpus : Tunis, Sousse, Hammamet (Wikivoyage) · Embeddings : {EMBED_MODEL.split('/')[-1]} · "
           f"Vector store : Chroma · LLM : {LLM_MODEL} (Groq)")

with st.spinner("Préparation de l'index…"):
    ensure_index()

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Paramètres")
    k = st.slider("Top-k", 1, 8, TOP_K)
    diagnostic = st.checkbox("Mode diagnostic (afficher les chunks récupérés)", value=False)
    st.success(f"Index prêt : {get_collection().count()} vecteurs")
    if st.button("Effacer l'historique"):
        st.session_state.history = []
        st.rerun()


def render(entry: dict):
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        st.write(entry["answer"])
        if entry["sources"]:
            st.markdown("**Sources :** " + " · ".join(f"`{city}` p.{page}" for city, page in entry["sources"]))
        if diagnostic:
            with st.expander("Chunks récupérés (diagnostic)", expanded=True):
                for i, c in enumerate(entry["chunks"], 1):
                    st.markdown(f"**[{i}]** `{c['source']}` p.{c['page']} · chunk {c['chunk']} · "
                                f"distance cosinus = {c['distance']:.3f}")
                    st.text(c["text"])


for entry in st.session_state.history:
    render(entry)

question = st.chat_input("Posez votre question sur Tunis, Sousse ou Hammamet…")
if question:
    with st.spinner("Recherche et génération…"):
        try:
            result = answer_question(question, k)
        except Exception as exc:   # ex. limite de requêtes de l'API Groq
            st.error(f"Le modèle n'a pas pu répondre ({type(exc).__name__}). Réessayez dans un moment.")
            st.stop()
    entry = {"question": question, **result}
    st.session_state.history.append(entry)
    render(entry)
