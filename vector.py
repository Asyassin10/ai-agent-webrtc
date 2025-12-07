import os
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
import ollama
from loguru import logger

# ============================================
# CONFIGURATION
# ============================================
HARVARD_DIR = "./harvard"
COLLECTION_NAME = "harvard"
EMBEDDING_MODEL = "qwen3-embedding:8b"  # New multilingual model!
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
QDRANT_URL = "http://localhost:6333"

logger.add("chunking.log", level="DEBUG")


def read_file(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        
        if end < text_len:
            para_break = text.rfind("\n\n", start, end)
            if para_break > start + chunk_size // 2:
                end = para_break + 2
            else:
                sentence_break = max(
                    text.rfind(". ", start, end),
                    text.rfind("? ", start, end),
                    text.rfind("! ", start, end),
                    text.rfind("\n", start, end)
                )
                if sentence_break > start + chunk_size // 2:
                    end = sentence_break + 1
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap
    
    return chunks


def get_embedding(text: str) -> list[float]:
    response = ollama.embeddings(model=EMBEDDING_MODEL, prompt=text)
    return response["embedding"]


def get_embedding_dimension() -> int:
    test_embedding = get_embedding("test")
    return len(test_embedding)


def process_files():
    client = QdrantClient(url=QDRANT_URL)
    
    logger.info(f"🤖 Using embedding model: {EMBEDDING_MODEL}")
    logger.info("Getting embedding dimension...")
    embedding_dim = get_embedding_dimension()
    logger.info(f"Embedding dimension: {embedding_dim}")
    
    # Delete and recreate collection
    try:
        client.delete_collection(collection_name=COLLECTION_NAME)
        logger.info(f"Deleted existing collection: {COLLECTION_NAME}")
    except:
        pass
    
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=embedding_dim,
            distance=Distance.COSINE
        )
    )
    logger.info(f"Created collection: {COLLECTION_NAME}")
    
    harvard_path = Path(HARVARD_DIR)
    txt_files = list(harvard_path.glob("*.txt"))
    
    logger.info(f"Found {len(txt_files)} text files")
    
    points = []
    chunk_id = 0
    
    for file_path in txt_files:
        logger.info(f"Processing: {file_path.name}")
        
        content = read_file(str(file_path))
        chunks = chunk_text(content)
        logger.info(f"  -> {len(chunks)} chunks")
        
        for i, chunk in enumerate(chunks):
            embedding = get_embedding(chunk)
            
            point = PointStruct(
                id=chunk_id,
                vector=embedding,
                payload={
                    "text": chunk,
                    "source": file_path.name,
                    "chunk_index": i,
                    "total_chunks": len(chunks)
                }
            )
            points.append(point)
            
            chunk_id += 1
            
            if chunk_id % 10 == 0:
                logger.info(f"  Embedded {chunk_id} chunks...")
    
    logger.info(f"Adding {len(points)} chunks to Qdrant...")
    
    batch_size = 100
    for i in range(0, len(points), batch_size):
        end = min(i + batch_size, len(points))
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[i:end]
        )
        logger.info(f"  Added batch {i//batch_size + 1}/{(len(points)-1)//batch_size + 1}")
    
    logger.info(f"✅ Done! Total chunks: {len(points)}")
    
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Total chunks: {len(points)}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print("="*50)


def test_query(query: str, n_results: int = 3):
    client = QdrantClient(url=QDRANT_URL)
    
    query_embedding = get_embedding(query)
    
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=n_results
    )
    
    print(f"\n🔍 Query: {query}")
    print("-"*50)
    
    for i, result in enumerate(results.points):
        print(f"\n📄 Result {i+1} (score: {result.score:.4f})")
        print(f"   Source: {result.payload['source']}")
        print(f"   Content: {result.payload['text'][:150]}...")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "query":
        query = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "How to apply?"
        test_query(query)
    elif len(sys.argv) > 1 and sys.argv[1] == "test":
        print("\n🧪 Testing MULTILINGUAL queries:\n")
        test_query("How do I apply to Harvard?")  # English
        test_query("Comment postuler à Harvard?")  # French
        test_query("كيف أتقدم إلى هارفارد؟")  # Arabic
        test_query("ما هي شروط القبول؟")  # Arabic: admission requirements
    else:
        process_files()
        
        print("\n\n🧪 Testing MULTILINGUAL queries:\n")
        test_query("How do I apply to Harvard?")
        test_query("Comment postuler à Harvard?")
        test_query("كيف أتقدم إلى هارفارد؟")