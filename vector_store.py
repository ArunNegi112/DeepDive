from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os


load_dotenv()
COLLECTION_NAME = os.getenv("COLLECTION_NAME")
EMBED_MODEL = os.getenv("EMBED_MODEL")
# DB_PATH = "vector_db"


embedding_model = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    ## Remove the comments below when we use - google/embeddinggemma-300m
    # encode_kwargs={"prompt_name": "document", "normalize_embeddings": True},
    # query_encode_kwargs={"prompt_name": "query", "normalize_embeddings": True}
)

VECTOR_SIZE = len(embedding_model.embed_query("dimension probe"))


client = QdrantClient(host='localhost', port=6333)
if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=VECTOR_SIZE,
        distance=Distance.COSINE
    )
)

def get_vector_store():
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embedding_model
    )


### To run this file 
#initialze Qdrant image using docker by
#running this in powershell - 
'''
docker run -d `
    --name qdrant `
    -p 6333:6333 `
    -p 6334:6334 `
    -v qdrant_storage:/qdrant/storage `
    qdrant/qdrant
'''

# or just run the container from docker desktop

'''
This will:
- Download the Qdrant image if necessary.
- Start the Qdrant server.
- Expose HTTP API on port 6333.
- Expose gRPC API on port 6334.
- Persist your database using a Docker volume named qdrant_storage.
'''
