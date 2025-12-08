import os
import requests
import json
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from loguru import logger
import hashlib
import time

# ============================================
# CONFIGURATION
# ============================================
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "harvard"
DATA_FOLDER = "./harvard"

# OpenRouter API
OPENROUTER_API_KEY = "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"
EMBEDDING_MODEL = "openai/text-embedding-3-large"
OPENROUTER_EMBEDDING_URL = "https://openrouter.ai/api/v1/embeddings"
EMBEDDING_DIMENSIONS = 3072  # text-embedding-3-large dimensions

# Chunking settings
CHUNK_SIZE = 1000  # characters per chunk
CHUNK_OVERLAP = 200  # overlap between chunks


def get_embedding(text: str) -> list[float]:
    """Get embedding from OpenRouter API"""
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    
    data = {
        "model": EMBEDDING_MODEL,
        "input": text,
        "encoding_format": "float"
    }
    
    response = requests.post(OPENROUTER_EMBEDDING_URL, headers=headers, json=data)
    response.raise_for_status()
    
    result = response.json()
    return result["data"][0]["embedding"]


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Get embeddings for multiple texts in one API call"""
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    
    data = {
        "model": EMBEDDING_MODEL,
        "input": texts,
        "encoding_format": "float"
    }
    
    response = requests.post(OPENROUTER_EMBEDDING_URL, headers=headers, json=data)
    response.raise_for_status()
    
    result = response.json()
    # Sort by index to ensure correct order
    embeddings_data = sorted(result["data"], key=lambda x: x["index"])
    return [item["embedding"] for item in embeddings_data]


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks"""
    chunks = []
    start = 0
    text = text.strip()
    
    while start < len(text):
        end = start + chunk_size
        
        # Try to find a good break point (newline or period)
        if end < len(text):
            # Look for paragraph break first
            newline_pos = text.rfind('\n\n', start, end)
            if newline_pos > start + chunk_size // 2:
                end = newline_pos + 2
            else:
                # Look for sentence break
                period_pos = text.rfind('. ', start, end)
                if period_pos > start + chunk_size // 2:
                    end = period_pos + 2
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap
        if start < 0:
            start = 0
    
    return chunks


def generate_id(text: str, source: str) -> str:
    """Generate a unique ID for a chunk"""
    content = f"{source}:{text[:100]}"
    return hashlib.md5(content.encode()).hexdigest()


def load_documents(folder: str) -> list[dict]:
    """Load all .txt files from folder and chunk them"""
    documents = []
    folder_path = Path(folder)
    
    for file_path in folder_path.glob("*.txt"):
        logger.info(f"📄 Loading: {file_path.name}")
        
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Chunk the document
        chunks = chunk_text(content)
        logger.info(f"   → {len(chunks)} chunks created")
        
        for i, chunk in enumerate(chunks):
            documents.append({
                "id": generate_id(chunk, file_path.name),
                "text": chunk,
                "source": file_path.name,
                "chunk_index": i
            })
    
    return documents


def create_collection(client: QdrantClient, collection_name: str, vector_size: int):
    """Create or recreate Qdrant collection"""
    # Check if collection exists
    collections = client.get_collections().collections
    exists = any(c.name == collection_name for c in collections)
    
    if exists:
        logger.warning(f"⚠️  Collection '{collection_name}' exists. Deleting...")
        client.delete_collection(collection_name)
    
    # Create new collection
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE
        )
    )
    logger.info(f"✅ Created collection '{collection_name}' with {vector_size} dimensions")


def index_documents(client: QdrantClient, collection_name: str, documents: list[dict], batch_size: int = 20):
    """Embed and index documents into Qdrant"""
    total = len(documents)
    logger.info(f"📊 Indexing {total} documents...")
    
    points = []
    
    for i in range(0, total, batch_size):
        batch = documents[i:i + batch_size]
        texts = [doc["text"] for doc in batch]
        
        logger.info(f"   Embedding batch {i // batch_size + 1}/{(total + batch_size - 1) // batch_size}...")
        
        try:
            embeddings = get_embeddings_batch(texts)
            
            for doc, embedding in zip(batch, embeddings):
                point = PointStruct(
                    id=doc["id"],
                    vector=embedding,
                    payload={
                        "text": doc["text"],
                        "source": doc["source"],
                        "chunk_index": doc["chunk_index"]
                    }
                )
                points.append(point)
            
            # Small delay to avoid rate limiting
            time.sleep(0.5)
            
        except Exception as e:
            logger.error(f"❌ Error embedding batch: {e}")
            # Try one by one
            for doc in batch:
                try:
                    embedding = get_embedding(doc["text"])
                    point = PointStruct(
                        id=doc["id"],
                        vector=embedding,
                        payload={
                            "text": doc["text"],
                            "source": doc["source"],
                            "chunk_index": doc["chunk_index"]
                        }
                    )
                    points.append(point)
                    time.sleep(0.3)
                except Exception as e2:
                    logger.error(f"❌ Skipping chunk: {e2}")
    
    # Upsert all points
    if points:
        logger.info(f"💾 Upserting {len(points)} points to Qdrant...")
        
        # Upsert in batches of 100
        for i in range(0, len(points), 100):
            batch_points = points[i:i + 100]
            client.upsert(
                collection_name=collection_name,
                points=batch_points
            )
        
        logger.info(f"✅ Successfully indexed {len(points)} documents!")
    else:
        logger.error("❌ No points to index!")


def test_search(client: QdrantClient, collection_name: str, query: str):
    """Test search functionality"""
    logger.info(f"\n🔍 Testing search: '{query}'")
    
    query_embedding = get_embedding(query)
    
    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=3
    )
    
    for i, result in enumerate(results.points):
        logger.info(f"\n--- Result {i + 1} (score: {result.score:.3f}) ---")
        logger.info(f"Source: {result.payload['source']}")
        logger.info(f"Text: {result.payload['text'][:200]}...")


def main():
    logger.info("=" * 50)
    logger.info("Harvard Data Indexer - OpenRouter Embeddings")
    logger.info("=" * 50)
    
    # Connect to Qdrant
    logger.info(f"\n📡 Connecting to Qdrant at {QDRANT_URL}...")
    client = QdrantClient(url=QDRANT_URL)
    
    # Load documents
    logger.info(f"\n📂 Loading documents from '{DATA_FOLDER}'...")
    documents = load_documents(DATA_FOLDER)
    logger.info(f"📚 Total chunks: {len(documents)}")
    
    # Create collection
    logger.info(f"\n🗄️  Setting up collection...")
    create_collection(client, COLLECTION_NAME, EMBEDDING_DIMENSIONS)
    
    # Index documents
    logger.info(f"\n🚀 Starting indexing...")
    index_documents(client, COLLECTION_NAME, documents)
    
    # Test search
    test_queries = [
        "How to apply to Harvard?",
        "What courses are available?",
        "Student support services"
    ]
    
    for query in test_queries:
        test_search(client, COLLECTION_NAME, query)
    
    logger.info("\n" + "=" * 50)
    logger.info("✅ Indexing complete!")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()