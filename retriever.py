from dotenv import load_dotenv
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_groq import ChatGroq
from qdrant_client import models

from vector_store import get_vector_store

load_dotenv()
RETRIEVER_LLM = "openai/gpt-oss-120b"
base_model = ChatGroq(model=RETRIEVER_LLM, temperature=0)

multi_query_prompt = PromptTemplate(
    template=(
        "You are part of a RAG based AI research assistant. Generate 3 different "
        "versions of the given user question, to be used to retrieve relevant "
        "documents from a vector database. By offering multiple perspectives on "
        "the question, you help overcome limitations of distance-based similarity "
        "search. Output only the 3 questions, one per line, with no numbering, "
        "bullets or extra text.\nOriginal question: {question}"
    ),
    input_variables=["question"],
)


def get_retriever(user_id: str, chat_id:str) -> BaseRetriever:
    user_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.user_id",
                match=models.MatchValue(value=str(user_id)),
            ),
            models.FieldCondition(
                key="metadata.chat_id",
                match=models.MatchValue(value=str(chat_id))
            )
        ]
    )

    vector_store = get_vector_store()
    base_retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 20, "filter": user_filter},
    )

    return MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=base_model,
        include_original=True,
        prompt=multi_query_prompt,
    )