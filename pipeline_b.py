import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# --- Config (same as Pipeline A, so only retrieval method differs) ---
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3

def load_and_chunk(file_path="sample_doc.txt"):
    """Identical chunking to Pipeline A on purpose — keeps the comparison fair."""
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    return chunks

def build_bm25_retriever(chunks):
    """No embeddings, no vector store — pure keyword/term-frequency matching."""
    retriever = BM25Retriever.from_documents(chunks)
    retriever.k = TOP_K
    return retriever

def build_rag_chain(retriever):
    """Same prompt + same LLM as Pipeline A — only the retriever changes."""
    llm = ChatGroq(model="openai/gpt-oss-120b", api_key=os.getenv("GROQ_API_KEY"))

    prompt = ChatPromptTemplate.from_template(
        """Answer the question using ONLY the context below. 
        If the answer isn't in the context, say "I don't know."

        Context:
        {context}

        Question: {input}
        """
    )

    combine_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, combine_chain)
    return rag_chain

def get_pipeline_b():
    """Same entry-point shape as get_pipeline_a() — Day 4's batch runner
    will call both the same way."""
    chunks = load_and_chunk()
    retriever = build_bm25_retriever(chunks)
    rag_chain = build_rag_chain(retriever)
    return rag_chain