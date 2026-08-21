"""Streamlit RAG app for asking questions about uploaded notes and PDFs."""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

try:
	from pypdf import PdfReader
except ImportError:
	PdfReader = None

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
	from langchain_huggingface import HuggingFaceEmbeddings
	from langchain_community.vectorstores import FAISS
except ImportError:
	HuggingFaceEmbeddings = None
	FAISS = None


OLLAMA_URL = "http://localhost:11434/api/generate"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


st.set_page_config(page_title="Document RAG", page_icon="R", layout="wide")
st.title("Document RAG")
st.caption("Upload notes or PDFs, retrieve relevant passages, and ask Ollama questions about them.")


def read_uploaded_file(uploaded_file: Any) -> str:
	if uploaded_file.name.lower().endswith(".pdf"):
		if PdfReader is None:
			raise RuntimeError("PDF support is missing. Install it with: python -m pip install pypdf")
		reader = PdfReader(uploaded_file)
		return "\n".join(page.extract_text() or "" for page in reader.pages)
	return uploaded_file.getvalue().decode("utf-8", errors="ignore")


def build_vector_store(uploaded_files: list[Any]) -> tuple[Any, int]:
	documents = []
	for uploaded_file in uploaded_files:
		text = read_uploaded_file(uploaded_file)
		if text.strip():
			documents.append(Document(page_content=text, metadata={"source": uploaded_file.name}))

	if not documents:
		raise ValueError("The uploaded files contain no readable text.")
	splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
	chunks = splitter.split_documents(documents)
	embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
	return FAISS.from_documents(chunks, embeddings), len(chunks)


def ask_ollama(question: str, context: str, model: str) -> str:
	prompt = (
		"Answer only using the document context below. If the answer is not present, "
		"say that the uploaded documents do not contain enough information. "
		"Mention the source filename when useful.\n\n"
		f"Document context:\n{context}\n\nQuestion: {question}"
	)
	response = requests.post(
		OLLAMA_URL,
		json={"model": model, "prompt": prompt, "stream": False},
		timeout=120,
	)
	response.raise_for_status()
	answer = response.json().get("response", "").strip()
	return answer or "Ollama returned an empty answer."


if "messages" not in st.session_state:
	st.session_state.messages = []
if "vector_store" not in st.session_state:
	st.session_state.vector_store = None
if "chunk_count" not in st.session_state:
	st.session_state.chunk_count = 0


with st.sidebar:
	st.header("Documents")
	uploaded_files = st.file_uploader(
		"Upload notes or PDFs",
		type=["txt", "md", "pdf"],
		accept_multiple_files=True,
	)
	model = st.text_input("Ollama model", value=os.getenv("OLLAMA_MODEL", "mistral"))
	top_k = st.slider("Retrieved passages", min_value=1, max_value=8, value=4)

	if st.button("Index documents", type="primary", use_container_width=True):
		if not uploaded_files:
			st.warning("Upload at least one document first.")
		elif HuggingFaceEmbeddings is None or FAISS is None:
			st.error("Install the vector search packages from requirements.txt first.")
		else:
			with st.spinner("Reading documents and building the search index..."):
				try:
					st.session_state.vector_store, st.session_state.chunk_count = build_vector_store(
						uploaded_files
					)
					st.session_state.messages = []
					st.success(f"Indexed {st.session_state.chunk_count} text chunks.")
				except Exception as error:
					st.session_state.vector_store = None
					st.error(f"Could not index documents: {error}")

	if st.session_state.vector_store is not None:
		st.info(f"Search index ready: {st.session_state.chunk_count} chunks")
	if st.button("Clear conversation", use_container_width=True):
		st.session_state.messages = []
		st.rerun()


for message in st.session_state.messages:
	with st.chat_message(message["role"]):
		st.markdown(message["content"])


question = st.chat_input("Ask a question about your documents")
if question:
	st.session_state.messages.append({"role": "user", "content": question})
	with st.chat_message("user"):
		st.markdown(question)

	with st.chat_message("assistant"):
		if st.session_state.vector_store is None:
			answer = "Index your uploaded documents from the sidebar before asking a question."
		else:
			with st.spinner("Searching documents and asking Ollama..."):
				try:
					matches = st.session_state.vector_store.similarity_search(question, k=top_k)
					context = "\n\n".join(
						f"[{document.metadata.get('source', 'document')}]\n{document.page_content}"
						for document in matches
					)
					answer = ask_ollama(question, context, model.strip() or "mistral")
				except requests.exceptions.ConnectionError:
					answer = "Could not connect to Ollama. Start Ollama and try again."
				except requests.exceptions.Timeout:
					answer = "Ollama timed out. Try a smaller question or model."
				except requests.exceptions.HTTPError as error:
					answer = f"Ollama request failed: {error}"
				except (ValueError, TypeError) as error:
					answer = f"The response was invalid: {error}"
		st.markdown(answer)
		st.session_state.messages.append({"role": "assistant", "content": answer})
