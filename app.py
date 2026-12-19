"""Streamlit UI. Run: streamlit run app.py"""
from pathlib import Path

import streamlit as st

from rag import RagIndex

DATA = Path("data")
DATA.mkdir(exist_ok=True)

st.title("DocMind: Chat with your documents")
import os

PASSWORD = os.getenv("APP_PASSWORD")
if PASSWORD:
    if st.session_state.get("authed") != True:
        entered = st.text_input("Password", type="password")
        if entered == PASSWORD:
            st.session_state["authed"] = True
            st.rerun()
        elif entered:
            st.error("Wrong password")
        st.stop()

uploads = st.sidebar.file_uploader("Add documents (.txt, .md, .pdf)", accept_multiple_files=True)
for f in uploads or []:
    (DATA / f.name).write_bytes(f.getbuffer())
k = st.sidebar.slider("Chunks to retrieve (k)", 1, 8, 4)


@st.cache_resource(show_spinner="Indexing documents...")
def build(_signature):
    return RagIndex(DATA)


signature = tuple(sorted((p.name, p.stat().st_size) for p in DATA.glob("*")))
index = build(signature)

question = st.text_input("Ask a question about your documents")
if question:
    with st.spinner("Thinking..."):
        answer, hits = index.answer(question, k)
    st.markdown(answer)
    st.subheader("Sources")
    for n, h in enumerate(hits, 1):
        with st.expander(f"[{n}] {h['source']} (similarity {h['score']:.2f})"):
            st.write(h["text"])
