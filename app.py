"""Ask questions about Access-A-Ride rules and audits, with checked citations.

Run:  uv run streamlit run app.py
"""

import streamlit as st

from transit_docs_rag.answer import DEFAULT_MODEL, ask
from transit_docs_rag.ingest import DOCS
from transit_docs_rag.retrieve import METHODS, Retriever

st.set_page_config(page_title="Access-A-Ride Docs Q&A", page_icon="📄", layout="wide")


@st.cache_resource
def get_retriever():
    return Retriever()


st.title("Access-A-Ride Docs Q&A")
st.caption("Answers come only from public documents: the 2024 rider guide, federal ADA paratransit "
           "rules (49 CFR 37 Subpart F) and four NYC and NY State audits. Every quote is checked "
           "against its source.")

with st.sidebar:
    method = st.selectbox("Retrieval", METHODS, index=METHODS.index("hybrid"))
    k = st.slider("Passages given to the model", 3, 10, 6)
    model = st.text_input("Model", DEFAULT_MODEL)
    st.markdown("**Sources**")
    for _, title, url in DOCS.values():
        st.markdown(f"- [{title}]({url})")

question = st.chat_input("e.g. How late can I cancel a trip?")
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the documents..."):
            try:
                res = ask(question, get_retriever(), k=k, method=method, model=model)
            except RuntimeError as e:
                st.error(f"Claude call failed: {e}")
                st.stop()
        (st.write if res.answerable else st.info)(res.answer)
        if res.citations:
            st.markdown("**Sources**")
            chunks = {c["id"]: c for c in get_retriever().chunks}
            for c in res.citations:
                src = chunks.get(c["chunk_id"], {})
                badge = "✅ verified" if c["verified"] else "⚠️ quote not found in source"
                st.markdown(f"> {c['quote']}\n\n{badge} · [{src.get('title', c['chunk_id'])}]"
                            f"({src.get('url', '')}), {src.get('location', '')}")
        with st.expander("Retrieved passages"):
            for cid in res.retrieved:
                st.caption(cid)
