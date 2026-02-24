import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

load_dotenv()

EMBEDDINGS_API_KEY = os.getenv("EMBEDDINGS_API_KEY", "key")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("COLLECTION_NAME", "policy_documents")
PDF_PATH = os.getenv("PDF_PATH", "document.pdf")

embeddings = OpenAIEmbeddings(
    model="text-embedding-nomic-embed-text-v2-moe@f32",
    base_url=LLM_BASE_URL,
    api_key=EMBEDDINGS_API_KEY,
    check_embedding_ctx_length=False
)

if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"PDF file not found: {PDF_PATH}")

pdf_loader = PyPDFLoader(PDF_PATH)
pages = pdf_loader.load()
print(f"Found {len(pages)} pages in {PDF_PATH}")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(pages)
client = QdrantClient(url=QDRANT_URL)
collections = [c.name for c in client.get_collections().collections]

if COLLECTION in collections:
    info = client.get_collection(COLLECTION)
    if info.points_count and info.points_count > 0:
        print(f"Collection '{COLLECTION}' already exists with {info.points_count} points. Ingestion skipped.")
    else:
        QdrantVectorStore.from_documents(
            documents=chunks, embedding=embeddings, url=QDRANT_URL, collection_name=COLLECTION
        )
        print(f"Ingested documents to the empty collection: {COLLECTION}")
else:
    QdrantVectorStore.from_documents(
        documents=chunks, embedding=embeddings, url=QDRANT_URL, collection_name=COLLECTION
    )
    print(f"New collection '{COLLECTION}' created and documents ingested.")