from typing import TypedDict, Literal, Optional, Annotated
from pydantic import Field, BaseModel
from langgraph.graph import StateGraph, add_messages
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.prompt_values import ChatPromptValue
from langchain_groq import ChatGroq
from retriever import get_retriever



## ------------------- Define schemas

#Route Schema
class RoutingSchema(BaseModel):
    isret_req: Literal['yes', 'no'] = Field(
        description="'yes' if retrieval from the documents is required, 'no' if it is not"
    )

## ------------------- Define State
class ChatState(TypedDict):
    user_query: HumanMessage
    restructured_query: AIMessage
    messages: Annotated[list[BaseMessage], add_messages]
    isret_req: Literal['yes', 'no']
    retrieved_docs : list[Document]
    approved_docs : list[Document]
    formated_docs : str
    llm_response : AIMessage



## --------------------- Define Prompts

#Route LLM
system_prompt_routing = """You are the routing step in a research assistant that answers questions about the user's uploaded documents. Decide whether the user's latest message requires retrieving passages from those documents.

The default answer is 'yes'. Answer 'no' ONLY if the latest message clearly falls into one of these categories:
- a greeting, thanks, farewell, or small talk with no topic in it (e.g. "hi", "thanks!", "ok cool")
- a question about the conversation itself (e.g. "what did you just say?", "repeat that")
- a request to rewrite, shorten, translate, or reformat your previous answer, with no new information needed
- a question about you or what you can do (e.g. "what can you help with?")

Answer 'yes' for everything else, including any message that:
- contains a technical term, name, acronym, title, number, or topic that could possibly appear in a document, even if it is also a common word or a general concept
- asks about content, claims, data, methods, results, or conclusions
- asks to find, quote, compare, or summarize anything
- is a follow-up that could need new information (e.g. "what about the second dataset?")
- is a general knowledge or definition question (retrieval will simply find nothing if the documents don't cover it)

Before answering 'no', check: does the message contain any term or topic that the user's documents could plausibly mention? If yes, or if you are not completely certain, answer 'yes'.

Use the previous messages only to resolve what the latest message refers to. Judge the latest message."""
routing_prompt_temp = ChatPromptTemplate([
    ('system',system_prompt_routing),
    MessagesPlaceholder('messages'),
    ('human', "{user_query}")
])


#Query LLM
system_prompt_resquery = """You are the query-rewriting step in a research assistant's retrieval pipeline. Your only job is to rewrite the user's latest message into one standalone search query that will be used to retrieve passages from their uploaded documents.

Use the conversation history to:
- Replace pronouns and vague references ("it", "that paper", "the second method") with the explicit entities they refer to.
- Carry over context the latest message omits but depends on (topic, document, time frame, constraints).

Rules:
- Preserve the user's intent exactly. Do not add facts, assumptions, or topics they did not mention.
- Keep technical terms, names, acronyms, numbers, and quoted phrases verbatim.
- If the message is already standalone, return it unchanged apart from fixing typos and removing filler.
- If the message contains several distinct questions, merge them into one query that names each sub-topic.
- Do not answer the question, explain your changes, or add commentary.
- Reply in the same language as the user's latest message.

Output format: only the rewritten query as plain text on a single line, with no quotes, labels, or prefixes.

Examples:
History: user asked about the Docling parser for PDFs.
Latest: "does it handle tables?"
Output: Does the Docling parser handle tables in PDFs?

History: none.
Latest: "what r the main limitations of RAG??"
Output: What are the main limitations of RAG?"""
restructure_query_prompt_temp = ChatPromptTemplate([
    ('system', system_prompt_resquery),
    MessagesPlaceholder("messages"),
    ('human', "{user_query}")
])



## --------------------- Define LLMs

# Define Route LLM
route_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
structured_route_llm = route_llm.with_structured_output(schema=RoutingSchema)

# Define Query LLM
query_llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)




## ------------------- Define Nodes

#Route Query
def route(state: ChatState):
    route_chain = routing_prompt_temp | structured_route_llm
    result = route_chain.invoke(input={
        'user_query': state['user_query'].content,
        'messages': state['messages'][-2:],
        })

    return {'isret_req': result.isret_req}



#Restructure Query Node
def restructure_query(state:ChatState): 
    prompt = restructure_query_prompt_temp.invoke(
            input={
                'user_query': state['user_query'].content,
                'messages': state['messages'][-6:] 
            }) 
    query_chain = restructure_query_prompt_temp | query_llm

    return {'restructured_query': query_chain.invoke(input=prompt) }


#Retrieve Docs
def retrieve(state:ChatState):
    retriever = get_retriever()