"""
app.py
-------
Streamlit frontend for the AI-Powered Government Knowledge Repository.

Two panels:
  - Sidebar: upload PDFs, see ingested documents, remove documents.
  - Main: chat interface -- ask questions, see grounded answers with
    expandable, verifiable citations (document, page, excerpt).

Run with: streamlit run frontend/app.py
(Make sure the FastAPI backend is running first: uvicorn backend.main:app --reload)
"""

import requests
import streamlit as st

BACKEND_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Govt Knowledge Repository",
    page_icon="📚",
    layout="wide",
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {question, answer, citations, grounded}


# ---------------- Sidebar: document management ----------------
with st.sidebar:
    st.header("📁 Document Management")

    uploaded_file = st.file_uploader("Upload a government document (PDF)", type=["pdf"])
    if uploaded_file is not None:
        if st.button("Ingest Document", use_container_width=True):
            with st.spinner(f"Processing {uploaded_file.name} (extracting text, OCR if needed, embedding)..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    resp = requests.post(f"{BACKEND_URL}/upload", files=files, timeout=300)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(
                            f"✅ {data['filename']} ingested — "
                            f"{data['pages_processed']} pages, "
                            f"{data['chunks_created']} chunks "
                            f"({data['ocr_pages_used']} pages used OCR)."
                        )
                    else:
                        st.error(f"Failed: {resp.json().get('detail', resp.text)}")
                except requests.exceptions.ConnectionError:
                    st.error("Cannot reach backend. Is `uvicorn backend.main:app --reload` running?")

    st.divider()
    st.subheader("📚 Indexed Documents")

    try:
        docs_resp = requests.get(f"{BACKEND_URL}/documents", timeout=10)
        if docs_resp.status_code == 200:
            docs_data = docs_resp.json()
            if docs_data["documents"]:
                st.caption(f"Total chunks indexed: {docs_data['total_chunks']}")
                for doc_name in docs_data["documents"]:
                    col1, col2 = st.columns([4, 1])
                    col1.write(f"📄 {doc_name}")
                    if col2.button("🗑️", key=f"del_{doc_name}"):
                        requests.delete(f"{BACKEND_URL}/documents/{doc_name}")
                        st.rerun()
            else:
                st.caption("No documents uploaded yet.")
    except requests.exceptions.ConnectionError:
        st.warning("Backend not reachable. Start it with:\n`uvicorn backend.main:app --reload`")


# ---------------- Main: chat interface ----------------
st.title("📚 AI-Powered Government Knowledge Repository")
st.caption("Ask questions about uploaded orders, circulars, notifications, and policies. "
           "Every answer is grounded in your documents with verifiable citations.")

# Render past turns
for turn in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn["citations"]:
            with st.expander(f"📎 View {len(turn['citations'])} Citation(s)"):
                for c in turn["citations"]:
                    st.markdown(
                        f"**{c['marker']}** — *{c['document']}*, Page {c['page']}\n\n"
                        f"> {c['excerpt']}"
                    )
        if turn.get("related_provisions"):
            with st.expander(f"🔎 {len(turn['related_provisions'])} Related Provision(s) You May Want to Review"):
                for r in turn["related_provisions"]:
                    st.markdown(
                        f"*{r['document']}*, Page {r['page']}\n\n"
                        f"> {r['excerpt']}"
                    )

# New question input
question = st.chat_input("Ask a question about the uploaded documents...")

if question:
    st.session_state.chat_history.append({
        "question": question, "answer": "", "citations": [], "grounded": False, "related_provisions": []
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating a grounded answer..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/query",
                    json={"question": question},
                    timeout=600,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.write(data["answer"])

                    if data["citations"]:
                        with st.expander(f"📎 View {len(data['citations'])} Citation(s)"):
                            for c in data["citations"]:
                                st.markdown(
                                    f"**{c['marker']}** — *{c['document']}*, Page {c['page']}\n\n"
                                    f"> {c['excerpt']}"
                                )

                    if data.get("related_provisions"):
                        with st.expander(f"🔎 {len(data['related_provisions'])} Related Provision(s) You May Want to Review"):
                            for r in data["related_provisions"]:
                                st.markdown(
                                    f"*{r['document']}*, Page {r['page']}\n\n"
                                    f"> {r['excerpt']}"
                                )

                    st.session_state.chat_history[-1].update({
                        "answer": data["answer"],
                        "citations": data["citations"],
                        "grounded": data["grounded"],
                        "related_provisions": data.get("related_provisions", []),
                    })
                else:
                    error_msg = f"Error: {resp.json().get('detail', resp.text)}"
                    st.error(error_msg)
                    st.session_state.chat_history[-1]["answer"] = error_msg
            except requests.exceptions.ConnectionError:
                error_msg = "Cannot reach backend. Is `uvicorn backend.main:app --reload` running?"
                st.error(error_msg)
                st.session_state.chat_history[-1]["answer"] = error_msg
