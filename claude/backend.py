from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEmbeddings
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from pydantic import Field, BaseModel
from dotenv import load_dotenv
import os 
from langchain_chroma import Chroma
# from langchain_qdrant import QdrantVectorStore
from langchain_community.document_loaders import PyPDFLoader
# from langchain_unstructured import UnstructuredLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.retrievers.multi_query import MultiQueryRetriever, DEFAULT_QUERY_PROMPT
from langchain_core.prompts import PromptTemplate
from tavily import TavilyClient

# CHANGED: new import - our sqlite helper module (db.py) for document dedup tracking
import claude.db as db


load_dotenv()
#Define Langsmith project
os.environ['LANGSMITH_PROJECT'] = "DeepDive"

#--------------------------------------------------Define State--------------------------------------------
class ChatState(TypedDict, total=False):
    document_path: str = Field(description="Path to document file")
    user_input: str = Field(description="Original user input")
    # messages : Annotated[list[BaseMessage], add_messages]
    retrieved_docs: list[Document] = Field(description="List of relevant documents retrieved from vector space")
    formatted_doc: str = Field(description="A string containing content of all docs retrieved through vector space retriever in a manner that can be given to LLM")
    rag_response: AIMessage = Field(description="Response recived from chat llms based on retrieved documents")
    search_query: str = Field(description="An elaborated search query generated through LLM based on user input")
    search_results: dict = Field(description="Results after web search")
    formatted_results: str = Field(description="Format dictionary of results into string")
    search_response: AIMessage = Field(description="Final response recieved from LLM based on retrieved documents")
    final_response: AIMessage = Field(description="This is the final final response after reviewing both web and rag responses")


#-----------------------------------------------Define Prompt Templates------------------------------
#Define multi query retriever Prompt
multi_query_prompt = PromptTemplate(
    template=   #This template is take from DEFAULT_QUERY_PROMPT in multi_query module
        """You are part of a RAG based AI research model assistant. Your task is
    to generate 2 different versions of the given user
    question which will be used to retrieve relevant documents from a vector database which stores Research papers in it.
    By generating multiple perspectives on the user question,
    your goal is to help the user overcome some of the limitations
    of distance-based similarity search. Provide these alternative
    questions separated by newlines. Original question: {question}""",
    input_variables=['question']
)



#RAG based response prompt template
rag_response_prompt_template = PromptTemplate(
    template=""" 
    You are a part of a RAG based AI research assistant, You will recived multiple documents (which are part of a research paper) and a user query.
    Based on those documents try to answer the user query. If you dont have sufficient data, just tell the user that you dont have sufficient data. Do not give out of context answers. \n
    documents:\n {docs} \n\n 
    user query: {user_query}
""",
    input_variables=['docs', 'user_query']
)



#Generate Search Query prompt template
search_query_prompt = PromptTemplate(
    template=""" 
You are a language ai assistent. Your task is to understand the users original query and generate a more elaborated and completed browser search query which will be feeded to further search tool. 
The response should only contain a search query 
original user query : "{user_input}"
""",
input_variables=['user_input']
)



#Search based response prompt template
search_based_response_prompt = PromptTemplate(
    template=""" 
Based on given web search responses, answer the users query in natural language.
In your response, always include the source URLs.
User Input: "{user_input}"
Search Responses:
    {formatted_search_results}
""",
input_variables=['user_input', 'formatted_search_results']
)


#Summary prompt template
final_response_prompt = PromptTemplate(
    template="""
You are a helpful AI research assistent.
Your task is to review two responses - one coming from a RAG based system and, one coming from web search. And merge those responses into one, so user gets a high quality answer.  
Strictly follow these instructions:
- If there is any contradiction, prioritize RAG response
- Tell the user about the source of response always. For response coming from web search, if URL is available, show that to user exactly as it is.

User Query: "{user_input}"

RAG Response: 
    {rag_response}


Web Search Response:
    {web_search_response}
""",
    input_variables=['user_input', 'rag_response', 'web_search_response']
)

#-----------------------------------------------Define Models----------------------------------------
##Embedding model
embed_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")


##Base LLM for Multiquery retriever
base_llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct", 
    task='text-generation'
)
base_model = ChatHuggingFace(llm = base_llm)


##Chat LLM for RAG based response
chat_llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct", 
    task='conversational'
)
chat_model = ChatHuggingFace(llm = chat_llm)


##Schema LLM and to generate search query for web search
query_llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Flash",   
    task='text-generation'
)
query_model = ChatHuggingFace(llm = query_llm)
class QuerySchema(TypedDict):
    query: str = Field(
        description="A single elaborated search query based on the user's input.")
structured_query_model = query_model.with_structured_output(schema=QuerySchema)


##Chat LLM for web search based response and Final summarized response
response_llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational",
    temperature=0.5
)
response_model = ChatHuggingFace(llm = response_llm)



#------------------------------------------------Define Functions---------------------------------------
## _______________For RAG______________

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
vector_store = Chroma(
embedding_function=embed_model,
persist_directory="vector_db_1",
collection_name="sample_embeddings"
)

def embed_docs(docs:list[Document]):
    vector_store.add_documents(docs)
    print("Docs added to vector db")

### Complete function that does all these tasks - loading, splitting, storing
def load_chunk_store(state:ChatState):
    """Function that takes a document, and load, split, store it in vector database"""
    path = state['document_path']
    documents = load_docs(path)
    chunks = split_docs(documents)
    embed_docs(chunks)


# CHANGED: new function (load_chunk_store above is untouched).
# This is the piece that answers your "don't re-embed on every user message" question.
# It wraps load_docs -> split_docs -> embed_docs (all unchanged) with a check against
# the `processed_documents` table in db.py, keyed on an MD5 hash of the file's content.
# Call this once when a document is uploaded/ingested - NOT inside the chat graph, and
# NOT on every user message. The chat graph (below) only ever reads from the vector
# store; it never re-ingests anything.
def ingest_document_if_needed(path: str):
    """Loads, splits, and embeds a document - but only if its content hasn't been
    embedded before. Safe to call on every upload; it's a no-op for duplicates."""
    if db.is_document_processed(path):
        print(f"Document already embedded, skipping ingestion: {path}")
        return {"status": "skipped", "path": path}

    documents = load_docs(path)
    chunks = split_docs(documents)
    embed_docs(chunks)
    db.mark_document_processed(path)
    return {"status": "ingested", "path": path}


### Retriever
#Define base retriever 
base_retriever = vector_store.as_retriever(
    search_type='mmr',
    search_kwargs={'k':2, 'lambda_mult':0.5}
)

#Define multi query retriever
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=base_model,
    include_original=True,
    prompt=multi_query_prompt
)

def retrieve_docs(state:ChatState):
    """Function that retrieves documents from vector db. Input = Query: str, Output = documents: list[Document]"""
    query = state['user_input']
    retrieved_docs = multi_query_retriever.invoke(input=query)
    return {'retrieved_docs': retrieved_docs}
# MultiQueryRetriever automatically performs the union of documents
# retrieved from all generated queries, removing duplicates.


### Format Docs to include some metadata into the prompt we going to give to chat llm
def format_retrieved_docs(state:ChatState) :
    """Formats the retrieved list of Documents into a string. Input=docs:list[document], Output=formatted_docs:str"""
    docs = state['retrieved_docs']
    formatted_doc = "\n\n".join(
        [f"{idx+1}:\nContent: '{doc.page_content}'  \n metadata: Page_Label='{doc.metadata['page_label']}' " for idx,doc in enumerate(docs)])
    return {'formatted_doc':formatted_doc}

### Generate response (RAG Based)
def generate_response_from_docs(state:ChatState):
    """Runs the LLM call and generate response based on Input query and retrieved documents. Input= user_query:str, Output= response: AIMessage"""
    user_query = state['user_input']
    documents = state['formatted_doc']
    query_prompt = rag_response_prompt_template.invoke({'docs':documents, 'user_query':user_query})
    response = chat_model.invoke(query_prompt)
    return {'rag_response':response}


##_______________For Web Search______________

### Generate Search Query
def generate_search_query(state:ChatState):
    """Generates a search query from user input. Input= user_input: str, Output=generated_query:str"""
    original_input = state['user_input']
    prompt = search_query_prompt.invoke({'user_input':original_input})
    search_query = structured_query_model.invoke(prompt)
    return {'search_query':search_query['query'], }


### Define web search function
tavily_api = os.getenv('TAVILY_API_KEY')
tavily_client = TavilyClient(api_key=tavily_api)

def tavily_search(state:ChatState):
    """Retrieves data from web. Input= query: str, Output = search_results: dict"""
    query = state['user_input']
    search_query = state['search_query']
    search_results = tavily_client.search(query=search_query, search_depth='advanced', max_results=3)
    return {'search_results':search_results}

### Format Search Results
def format_search_results(state:ChatState):
    search_results = state['search_results']
    """Formats the search_result into string. Input=search_results:dict, Output= Formatted_search_result:str"""
    formatted_search_result = "\n\n".join(
        [f"Result number: {idx+1}\nURL: {result['url']}\nContent: '{result['content']}'" 
        for idx, result in enumerate(search_results['results'])]
    )
    return {'formatted_results':formatted_search_result}


### Generate response (Web search Based)
def search_based_response(state:ChatState):
    """Runs the LLM call and generate response based on Input query and retrieved results."""
    query = state['user_input']
    formatted_search_result = state['formatted_results']
    response_prompt = search_based_response_prompt.invoke({'user_input': query, 'formatted_search_results': formatted_search_result})
    final_response = response_model.invoke(input=response_prompt)
    return {'search_response': final_response}



### Final summary function 
def final_response(state:ChatState):
    query = state['user_input']
    RAG_response = state['rag_response']
    Search_response = state['search_response']
    prompt = final_response_prompt.invoke(
        {'user_input': query, 
         'rag_response': RAG_response, 
         'web_search_response': Search_response
         })
    final_final_response = response_model.invoke(prompt)
    return {'final_response':final_final_response}



#------------------------------------------------Define Graph--------------------------------------
graph = StateGraph(ChatState)

graph.add_node("Retrieve", retrieve_docs)
graph.add_node("Format docs", format_retrieved_docs)
graph.add_node("Generate RAG Response", generate_response_from_docs)

graph.add_node("Generate Search Query", generate_search_query)
graph.add_node("Tavily Search", tavily_search)
graph.add_node("Format search results", format_search_results)
graph.add_node("Generate Web Search Response", search_based_response)

graph.add_node("Final Summarized and Reviewed Response", final_response, defer=True)



graph.add_edge(START, "Retrieve")
graph.add_edge("Retrieve", "Format docs")
graph.add_edge("Format docs", "Generate RAG Response")
graph.add_edge("Generate RAG Response", "Final Summarized and Reviewed Response")

graph.add_edge(START, "Generate Search Query")
graph.add_edge("Generate Search Query", "Tavily Search")
graph.add_edge("Tavily Search", "Format search results")
graph.add_edge("Format search results", "Generate Web Search Response")
graph.add_edge("Generate Web Search Response", "Final Summarized and Reviewed Response")

graph.add_edge("Final Summarized and Reviewed Response", END)

# CHANGED: your commented-out checkpointer block is now active. This is what lets you
# pass a thread_id through FastAPI and have LangGraph persist/resume each thread's
# graph state in checkpoints.db (separate file from app_data.db, which holds the
# human-readable chat_history table from db.py). check_same_thread=False is required
# because FastAPI can call this connection from different worker threads.
connection = sqlite3.connect("checkpoints.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=connection)
workflow = graph.compile(checkpointer=checkpointer)


# -----------------------------------Save the workflow png--------------------------------------
#Get the workflow png
# png_bytes = workflow.get_graph().draw_mermaid_png()
# with open("workflow.png", "wb") as f:
#     f.write(png_bytes)

# CHANGED: the old test-run block executed workflow.invoke(...) unconditionally at
# import time. That's fine for a standalone script, but it's broken for FastAPI -
# `import backend` in main.py would trigger a real workflow run (and a real Tavily/HF
# call) on every server startup. Moved behind `if __name__ == "__main__":` so it only
# runs when you execute `python backend.py` directly, and left otherwise identical.
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "thread-1"}}
    initial_state = {'user_input': "What is SHAP and LIME"}
    response = workflow.invoke(initial_state, config=config)
    print(type(response))
    print(response)


# # Also define a function that gives us all the thread_ids available in database
# def get_all_thread_ids() -> list:
#     for checkpoint in checkpointer.list(None):
#         threads = []
#         threads.append(checkpoint.config['configurable']['thread_id'])
#         threads = set(threads)
#     return list(threads)
