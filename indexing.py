from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_chroma import Chroma
# from langchain_qdrant import QdrantVectorStore
from langchain_community.document_loaders import PyPDFLoader
# from langchain_unstructured import UnstructuredLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate

'''
Indexing.py files Loads, Perform Chunking, and Embeds documents to Vector Database
'''


load_dotenv()


#-----------------------------------------------Define Models----------------------------------------
##Embedding model
embed_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    cache_folder="./embedding_model"
    )


#------------------------------------------------Define Functions---------------------------------------
### Document loader
def load_docs(path:str) -> list[Document]:
    """Function that loads document from PDFs"""
    loader = PyPDFLoader(
    file_path=path,
    extract_images=True, 
    mode='page', 
    images_inner_format='markdown-img',
    )

    docs = loader.load()
    return docs



### Text Splitter
splitter = RecursiveCharacterTextSplitter(
    separators=[],
    chunk_size = 1000,
    chunk_overlap=500
    )



def split_docs(docs:list[Document]) -> list[Document]:
    """Splits the documents into many smaller chunks. Input: list[Document], Output: list[Docuemnt]"""

    splits = splitter.split_documents(docs)
    return splits



### Embed Documents
#Define vector store 
#Use this Chroma database if it already exists. Otherwise create it.
vector_store = Chroma(
embedding_function=embed_model,
persist_directory="vector_db_1",
collection_name="sample_embeddings"
)

def embed_docs(docs:list[Document]):
    vector_store.add_documents(docs)
    print("Docs added to vector db")


### Overall Function
def persist(path:str) -> None:
    """Loads the document, Splits into chunks, Embedds into vector store"""
    docs = load_docs(path)
    splits = split_docs(docs)
    embed_docs(splits)
