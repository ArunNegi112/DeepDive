from dotenv import load_dotenv
import os
from langchain_docling import DoclingLoader
from langchain_docling.loader import HybridChunker, ExportType
from langchain_core.documents import Document
from vector_store import get_vector_store

'''
Indexing.py files Loads, Perform Chunking, Attach Metadata, and Embeds documents to Vector Database
'''

# Define Global Variables
load_dotenv()
EMBED_MODEL = os.getenv("EMBED_MODEL")


# ------------------Define Models ----------------------
##Chunker
chunker = HybridChunker(
    tokenizer=EMBED_MODEL,
    merge_peers=True,
    repeat_table_header=True,
    omit_header_on_overflow=False
)


#-------------------------------------Define Functions---------------------------------------
### Document loader
def load_docs(path:str) -> list[Document]:
    """Function that loads document from PDFs/DOCX/HTTP etc"""
    loader = DoclingLoader(
        file_path=path,
        export_type=ExportType.DOC_CHUNKS,
        chunker=chunker
    )

    docs = loader.load()
    return docs


### Attach Payload
def attach_payload(docs: list[Document], user_id:str, chat_id:str) -> None:
    """Attach user_id to each chunk in vector db"""
    for doc in docs:
        doc.metadata['user_id'] = user_id
        doc.metadata['chat_id'] = chat_id


### Embed Documents
def embed_docs(docs:list[Document]) -> None:
    vector_store = get_vector_store()
    vector_store.add_documents(docs)
    print("Documents added to vector db")
    



### Overall Function
def persist(path:str, user_id:str, chat_id:str) -> None:
    """Loads the document, Splits into chunks, Attach user_id, Embedds into vector store"""

    docs = load_docs(path)
    attach_payload(docs, user_id, chat_id)
    embed_docs(docs)
