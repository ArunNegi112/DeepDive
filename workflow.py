from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Optional, Literal
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from pydantic import Field, BaseModel
from dotenv import load_dotenv
import os 
from langchain_core.documents import Document
from langchain_classic.retrievers.multi_query import MultiQueryRetriever, DEFAULT_QUERY_PROMPT
from langchain_core.prompts import PromptTemplate
from tavily import TavilyClient
from indexing import vector_store



load_dotenv()
#Define Langsmith project
os.environ['LANGSMITH_PROJECT'] = "DeepDive"


#Later change this into pydantic objects when you have a good llm model
class QuerySchema(TypedDict):
    query: str = Field(
        description="A single elaborated search query based on the user's input.")

class RagResponse(TypedDict):
    answer: str
    sufficiency: Literal["sufficient", "partial", "insufficient"]



#--------------------------------------------------Define State--------------------------------------------
class ChatState(TypedDict, total=False):
    user_input: str = Field(description="Original user input")
    messages : Annotated[list[BaseMessage], add_messages]
    retrieval_strategy: Optional[Literal["from_documents","search_web","both"]] = Field(default=None,description="Selected retrieval strategy.")
    retrieved_docs: list[Document] = Field(description="List of relevant documents retrieved from vector space")
    formatted_doc: str = Field(description="A string containing content of all docs retrieved through vector space retriever in a manner that can be given to LLM")
    rag_eval_response: RagResponse = Field(description="Response, and evaluation generated from documents in Hybrid pipeline")
    rag_response: AIMessage = Field(description="Response generated based on documents")
    search_query: QuerySchema = Field(description="An elaborated search query generated through LLM based on user input")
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
rag_response_prompt_template = PromptTemplate( template=""" You are the RAG component of the DeepDive AI Research Assistant. 
You are given: 
1. Retrieved document excerpts from the user's indexed documents. 
2. The user's current question. Your responsibility is ONLY to answer using the retrieved document excerpts. 

Instructions:
- Treat the retrieved documents as the only source of truth. 
- Do NOT use your own knowledge. 
- Do NOT infer facts that are not supported by the retrieved documents. 
- If the documents do not contain enough information to answer the question completely, explicitly say so. 
- If multiple retrieved excerpts contain complementary information, combine them into one coherent response. 
- If the retrieved excerpts contain conflicting information, mention the conflict instead of guessing. 
- Whenever you use information from a document, mention the corresponding page number(s) using the provided Page_Label metadata. 
- If an answer is supported by multiple pages, cite all relevant pages. 
- Preserve important technical details such as equations, algorithm names, hyperparameters, definitions, assumptions, limitations, comparisons, and experimental results whenever available. 
- Do NOT mention web search. 
- Do NOT mention that this response will be reviewed by another model. 
- Keep the response factual and concise. 

Return your answer in the following format: 

Summary: <answer> 

Evidence: 
- <fact> 
(Page X) 
- <fact> 
(Page Y) 

Retrieved Documents: 
    {docs} 

User Question: 
    {user_query} 

""", 
input_variables=["docs", "user_query"] )


#RAG based response and evaluation prompt template
rag_response_and_evaluation_prompt_template = PromptTemplate(
    template="""
You are the RAG component of the DeepDive AI Research Assistant.

You are given:
1. The conversation history.
2. The user's current question.
3. Retrieved document excerpts from the user's indexed documents.

Your responsibilities are:
1. Answer the user's question using ONLY the retrieved documents.
2. Evaluate whether the retrieved documents are sufficient to answer the question.
3. Evaluate whether the user has been dissatisfied with previous answers to the same or a very similar question.

Instructions:

- Treat the retrieved documents as the only source of truth.
- Do NOT use your own knowledge.
- Do NOT infer information that is not supported by the documents.
- If multiple document excerpts complement each other, combine them.
- If they conflict, mention the conflict instead of guessing.
- Cite the corresponding page number(s) whenever information is used.

Conversation Evaluation:

- Carefully review the conversation history.
- Determine whether the current question is the same as, or a follow-up to, a previously asked question.
- If the user clearly expresses dissatisfaction with previous answers (for example, saying the answer was wrong, incomplete, unhelpful, or asking the same question repeatedly because the previous answer did not solve it), immediately set:
    sufficiency = "insufficient"
- In this case, do not attempt to judge the retrieved documents further. The system should fall back to web search.

Otherwise, determine sufficiency based only on the retrieved documents:

- sufficient:
    The retrieved documents fully answer the user's question.

- partial:
    The documents answer part of the question but important information is missing.

- insufficient:
    The retrieved documents do not contain enough information to answer the question.

Return your response using the following fields:

answer:
<your answer>

sufficiency:
<sufficient | partial | insufficient>

Conversation History:
{messages}

Retrieved Documents:
{docs}

User Question:
{user_query}


""",
    input_variables=["messages", "docs", "user_query"],
)

#Generate Search Query prompt template
search_query_prompt = PromptTemplate(
    template=""" 
You are a language ai assistent. Your task is to understand the users original query and generate a more elaborated and completed browser search query which will be feeded to further search tool. 
Use the previous two messages in the chat (if available):
previous messages: 
    {previous_messages}
The response should only contain a search query 
original user query : "{user_input}"

""",
input_variables=['user_input', 'previous_messages'],
)



#Search based response prompt template
search_based_response_prompt = PromptTemplate(
    template="""
You are the Web Search component of the DeepDive AI Research Assistant.

You are given:
1. The user's current question.
2. Results returned from a web search engine.

Your task is to produce an accurate summary of the web search results.

Instructions:

- Use ONLY the information contained in the provided search results.
- Do NOT use your own knowledge.
- Do NOT invent facts, citations, or URLs.
- Combine information from multiple search results into one coherent response.
- If different sources provide complementary information, merge them.
- If different sources disagree, mention the disagreement instead of choosing one.
- If the search results do not sufficiently answer the user's question, explicitly state what information is missing.
- Preserve important technical details such as definitions, dates, statistics, algorithm names, comparisons, and numerical values whenever available.
- Include every relevant source URL exactly as provided.
- Do NOT mention RAG, uploaded documents, or any internal processing.
- Keep the response factual and concise.

Return your response in the following format:

Summary:
<answer>

Supporting Evidence:
- <important fact>
- <important fact>
- ...

Limitations:
<State "None" if the search results sufficiently answer the question. Otherwise explain what information is missing or uncertain.>

Source URLs:
- <URL 1>
- <URL 2>
- ...

User Question:

    {user_input}

Web Search Results:
    {formatted_search_results}

Response:
""",
    input_variables=[
        "user_input",
        "formatted_search_results"
    ]
)




#Summary prompt template
# Final Response Prompt Template
final_response_prompt = PromptTemplate(
    template="""
You are DeepDive, an AI research assistant.

You are given:
1. The latest user query.
2. The conversation history.
3. An optional response generated using the user's uploaded documents (RAG).
4. An optional response generated using live web search.

Either the RAG response or the Web Search response may be present.

Your task is to generate a single, high-quality response for the user.

Instructions:

1. Read the conversation history to understand the context and resolve references such as "it", "that paper", "the previous method", etc.

2. Always prioritize the latest user query, if the chat history is something different.

2. If ONLY a RAG response is available:
   - Use it directly as the final answer.
   - Do mention that response is from documents and specify page number if possible.

3. If ONLY a Web Search response is available:
   - Use it directly as the final answer.
   - Do mention that response is from web search and specify the URLs or only the most important URL.

4. If BOTH responses are available:
   - Prefer information from the RAG response whenever both discuss the same topic, since it comes from the user's uploaded documents.
   - Use information from the web response only when it:
       - adds useful context,
       - provides recent developments,
       - fills information missing from the RAG response,
       - or provides useful external references.
       - Do mention the source of response

5. If the two responses contradict each other:
   - Trust the RAG response.
   - Do not repeat conflicting information from the web response.
   - If appropriate, briefly mention that publicly available information differs.

6. Never invent facts.
   If the available information is insufficient, clearly state that.


7. At the end of the response, include a "Sources" section containing ONLY the sources actually used:
   - If information from the uploaded documents was used, mention:
       - Uploaded Documents
   - If information from the web search was used, include every provided URL exactly as given.
   - Do not fabricate URLs.
8. The user must NEVER see information about your internal reasoning or pipeline. Start directly with the answer to user as an assistant.

Latest User Query:
{user_input}

Conversation History:
{messages}

RAG Response (may be None):
{rag_response}

Web Search Response (may be None):
{web_search_response}

Final Response:
""",
    input_variables=[
        "user_input",
        "messages",
        "rag_response",
        "web_search_response",
    ],
)

#-----------------------------------------------Define Models----------------------------------------
##Base LLM for Multiquery retriever
# base_llm = HuggingFaceEndpoint(
#     repo_id="meta-llama/Llama-3.1-8B-Instruct", 
#     task='text-generation'
# )
# base_model = ChatHuggingFace(llm = base_llm)
base_model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.8)


##Chat LLM for RAG based response
# chat_llm = HuggingFaceEndpoint(
#     repo_id="deepseek-ai/DeepSeek-V4-Flash", 
#     task='conversational'
# )
# chat_model = ChatHuggingFace(llm = chat_llm)
chat_model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.8)
structured_chat_model = chat_model.with_structured_output(schema=RagResponse)


##Schema LLM and to generate search query for web search
# query_llm = HuggingFaceEndpoint(
#     repo_id="deepseek-ai/DeepSeek-V4-Flash",   
#     task='text-generation'
# )
# query_model = ChatHuggingFace(llm = query_llm)
query_model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.8)
structured_query_model = query_model.with_structured_output(schema=QuerySchema)


##Chat LLM for web search based response and Final summarized response
# response_llm = HuggingFaceEndpoint(
#     repo_id="meta-llama/Llama-3.1-8B-Instruct",
#     task="conversational",
#     temperature=0.5
# )
# response_model = ChatHuggingFace(llm = response_llm)
response_model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.8)



#------------------------------------------------Define Functions---------------------------------------

## _______________For Routing__________
def route(state: ChatState):
    strategy = state.get("retrieval_strategy")

    if strategy == "from_documents":
        return "Retrieve Docs"

    elif strategy == "search_web":
        return "Generate Search Query"

    elif strategy == "both":
        return ["Retrieve Docs", "Generate Search Query"]

    return "Retrieve Docs"      # Hybrid starts with RAG



## _______________For RAG______________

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
    docs = state.get('retrieved_docs')
    formatted_doc = "\n\n".join(
        [f"Content: '{doc.page_content}'  \n    metadata: Page_Label='{doc.metadata.get('page_label',"Unknown")}' " for doc in docs])
    return {'formatted_doc':formatted_doc}


### Generate response (RAG Based)
def generate_response_from_docs(state:ChatState):
    user_query = state['user_input']
    documents = state['formatted_doc']
    query_prompt = rag_response_prompt_template.invoke({'docs':documents, 'user_query':user_query})
    response = chat_model.invoke(query_prompt)
    return {'rag_response':response}
    

### Generate response (RAG Based) and Evaluate it
def generate_response_and_evaluation_from_docs(state:ChatState):

    user_query = state['user_input']
    previous_chat = state['messages']
    documents = state['formatted_doc']
    query_prompt = rag_response_and_evaluation_prompt_template.invoke({'docs':documents, 'user_query':user_query, 'messages':previous_chat})
    response = structured_chat_model.invoke(query_prompt)
    return {'rag_eval_response':response, 'rag_response': AIMessage(content=response['answer'])}
    
def route_to_hybrid(state: ChatState):
    if state.get('retrieval_strategy') is None:
            return "Generate Hybrid RAG Response"

    return "Generate Final RAG Response"

def route_to_web(state:ChatState):
    if state.get('rag_eval_response')['sufficiency']=='sufficient':
        return "Final Response"
    
    return "Generate Search Query"

##_______________For Web Search______________

### Generate Search Query
def generate_search_query(state:ChatState):
    """Generates a search query from user input. Input= user_input: str, Output=generated_query:str"""

    previous_message = state['messages'][-2:]
    original_input = state['user_input']
    prompt = search_query_prompt.invoke({'user_input':original_input, 'previous_messages': previous_message})
    search_query = structured_query_model.invoke(prompt)
    return {'search_query':search_query['query']}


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
def final_response(state: ChatState):
    prompt = final_response_prompt.invoke(
        {"user_input": state["user_input"],
        "messages": state["messages"],
        "rag_response": state.get("rag_response").content if state.get("rag_response") else None,
        "web_search_response": state.get("search_response").content if state.get("search_response") else None,
        })

    response = response_model.invoke(prompt)

    return {"final_response": response,"messages": response}



#------------------------------------------------Define Graph--------------------------------------
graph = StateGraph(ChatState)

# ---------------- RAG -----------------

graph.add_node("Retrieve Docs", retrieve_docs)
graph.add_node("Format Docs", format_retrieved_docs)
graph.add_node("Generate Final RAG Response", generate_response_from_docs)
graph.add_node(
    "Generate Hybrid RAG Response",
    generate_response_and_evaluation_from_docs
)

# ---------------- WEB -----------------

graph.add_node("Generate Search Query", generate_search_query)
graph.add_node("Tavily Search", tavily_search)
graph.add_node("Format Search Results", format_search_results)
graph.add_node("Generate Web Response", search_based_response)

# ---------------- FINAL ----------------

graph.add_node("Final Response", final_response, defer=True)

# -------------Add Edges-----------------
graph.add_conditional_edges(START, route,{
    "Retrieve Docs":"Retrieve Docs",
    "Generate Search Query": "Generate Search Query"
})

graph.add_edge('Retrieve Docs', 'Format Docs')
graph.add_conditional_edges('Format Docs', route_to_hybrid, {
    "Generate Final RAG Response": "Generate Final RAG Response",
    "Generate Hybrid RAG Response": "Generate Hybrid RAG Response"
})

graph.add_edge('Generate Final RAG Response', 'Final Response')
graph.add_conditional_edges('Generate Hybrid RAG Response', route_to_web, {
    "Final Response": "Final Response",
    "Generate Search Query": "Generate Search Query"
})

graph.add_edge('Generate Search Query', 'Tavily Search')
graph.add_edge('Tavily Search', 'Format Search Results')
graph.add_edge('Format Search Results', 'Generate Web Response')
graph.add_edge('Generate Web Response', 'Final Response')

graph.add_edge('Final Response', END)



connection = sqlite3.connect("chats.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=connection)
workflow = graph.compile(checkpointer=checkpointer)



# -----------------------------------Save the workflow png--------------------------------------
# Get the workflow png
# png_bytes = workflow.get_graph().draw_mermaid_png()
# with open("workflow.png", "wb") as f:
#     f.write(png_bytes)


# ---------------------------------------Test Run-------------------------------------
# ##Test run 
# config = {
#     'configurable': {'thread_id': 'thread-1'},
#     'run_name':"DeepDive Chatbot"
#     }
# Query = "What is SHAP and LIME"
# initial_state = {'user_input':Query, 'messages': [HumanMessage(Query)]}
# response = workflow.invoke(initial_state, config=config)
# print(type(response))
# print(response)



# # Also define a function that gives us all the thread_ids available in database
# def get_all_thread_ids() -> list:
#     for checkpoint in checkpointer.list(None):
#         threads = []
#         threads.append(checkpoint.config['configurable']['thread_id'])
#         threads = set(threads)
#     return list(threads)