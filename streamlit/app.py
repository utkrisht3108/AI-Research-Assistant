import os
import requests
import streamlit as st
import pypdf

API_BASE = os.getenv("LANGGRAPH_API_BASE", "http://34.132.103.45:80").rstrip("/")

if "is_indexed" not in st.session_state:
    st.session_state["is_indexed"] = False

st.title("AI Research Assistant - Utkrisht Sharma (utkrishs)")

st.sidebar.header("Upload Papers and Select Domain")

uploaded_files = st.sidebar.file_uploader(
    "Upload academic papers (PDF or TXT)",
    type=["txt", "pdf"],
    accept_multiple_files=True,
)

domain = st.sidebar.selectbox("Domain", ["AI", "Security", "Other"])

if st.sidebar.button("Index Documents", use_container_width=True):
    if not uploaded_files:
        st.sidebar.error("Please upload at least one file.")
    else:
        file_contents = []
        file_names = []
        for f in uploaded_files:
            try:
                if f.name.lower().endswith(".pdf"):
                    pdf_reader = pypdf.PdfReader(f)
                    text = ""
                    for page in pdf_reader.pages:
                        text += page.extract_text() or ""
                    file_contents.append(text)
                else:
                    file_contents.append(f.getvalue().decode("utf-8"))
                file_names.append(f.name.rsplit(".", 1)[0])
            except Exception as e:
                st.sidebar.error(f"Error processing {f.name}: {e}")

        if not file_contents:
            st.sidebar.error("No valid content extracted from files.")
        else:
            paper_metadata = [
                {"title": name, "domain": domain, "source": ""}
                for name in file_names
            ]
            payload = {
                "input": {
                    "file_content": file_contents,
                    "domain": domain,
                    "paper_metadata": paper_metadata,
                }
            }
            with st.spinner(f"Indexing {len(uploaded_files)} file(s) for domain '{domain}'..."):
                try:
                    r = requests.post(f"{API_BASE}/invoke", json=payload, timeout=180)
                    r.raise_for_status()
                    st.session_state["is_indexed"] = True
                except Exception as e:
                    st.sidebar.error(f"Indexing failed: {e}")

prompt = st.text_input("Enter your query", disabled=not st.session_state["is_indexed"])

if not st.session_state["is_indexed"]:
    st.info("Index before querying.")

if st.button("Send", disabled=not st.session_state["is_indexed"]) and prompt:
    payload = {
        "input": {
            "question": prompt,
            "top_k": 4,
        }
    }

    with st.spinner("Thinking..."):
        try:
            r = requests.post(f"{API_BASE}/invoke", json=payload, timeout=120)
            r.raise_for_status()
            data = r.json()

            answer = data.get("answer", "No answer returned.")
            if isinstance(answer, list) and answer and isinstance(answer[0], dict):
                answer = answer[0].get("text", str(answer))

            st.markdown("### Answer")
            st.markdown(answer)

            papers = data.get("recommended_papers", [])
            if papers:
                st.markdown("### Recommended Research Papers")
                for idx, p in enumerate(papers, 1):
                    title = p.get("title", "Unknown")
                    source = p.get("source", "")
                    if source:
                        st.markdown(f"**{idx}. [{title}]({source})**")
                    else:
                        st.markdown(f"**{idx}. {title}**")

        except Exception as e:
            st.error(f"Error: {e}")
