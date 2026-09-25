import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# --- Config ---
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3
PERSIST_DIR = "chroma_db_a"

def load_and_chunk(file_path="sample_doc.txt"):
    """Naive fixed-size chunking — no semantic splitting, on purpose.
    Pipeline A is meant to be the plain baseline."""
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    return chunks

def build_vectorstore(chunks):
    """Local embeddings via sentence-transformers -> free, no API key needed."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    return vectorstore

def build_rag_chain(vectorstore):
    """Plain vector similarity retrieval -> no re-ranking, no hybrid search.
    This is Pipeline A's whole identity: simple baseline."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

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

def get_pipeline_a():
    """Single entry point Day 4's batch runner will import."""
    chunks = load_and_chunk()
    vectorstore = build_vectorstore(chunks)
    rag_chain = build_rag_chain(vectorstore)
    return rag_chain