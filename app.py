import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Sequence
import chainlit as cl
from unidecode import unidecode

from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langgraph.graph.message import add_messages
from langgraph.prebuilt.tool_node import ToolNode
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tools import tool
from langchain_qdrant import QdrantVectorStore

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "key")
EMBEDDINGS_API_KEY = os.getenv("EMBEDDINGS_API_KEY", "key")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("COLLECTION_NAME", "policy_documents")

embeddings = OpenAIEmbeddings(
    model="text-embedding-nomic-embed-text-v2-moe@f32",
    base_url=LLM_BASE_URL,
    api_key=EMBEDDINGS_API_KEY,
    check_embedding_ctx_length=False
)

llm = ChatOpenAI(
    api_key=OPENAI_API_KEY,
    base_url=LLM_BASE_URL,
    model="openai/gpt-oss-20b",
    streaming=True,
)

vectorstore = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    collection_name=COLLECTION,
    url=QDRANT_URL,
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

@tool
def retriever_tool(query: str) -> str:
    """
    This tool searches and returns information from the loaded policy and decision documents.
    Use this tool whenever you need to find specific rules, decisions, or articles from the official texts.
    """
    docs = retriever.invoke(query)

    if not docs:
        return "Couldn't find any relevant document in the database."

    results = []
    for doc in docs:
        page = doc.metadata.get("page")
        source_path = doc.metadata.get("source", "Unknown Document")
        file_name = os.path.basename(source_path)

        page_num = page + 1 if page is not None else "Unknown"

        results.append(f"Document Name: {file_name}\nPage Number: {page_num}\nContent:\n{doc.page_content}")

    return "\n\n".join(results)

tools = [retriever_tool]
llm_with_tools = llm.bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def should_continue(state: AgentState):
    """Check if the last message contains tool calls."""
    result = state['messages'][-1]
    return hasattr(result, 'tool_calls') and len(result.tool_calls) > 0

system_prompt = """
You are an intelligent AI assistant who answers questions based on the official decision documents and policies loaded into your knowledge base.
Use the retriever tool available to answer questions about these documents. You can make multiple calls if needed.
If you need to look up some information before asking a follow up question, you are allowed to do that!
If you cannot find a relevant document from the database, do not answer off-topic questions. Gently reply that you can only assist with the loaded policy documents.
Please always cite the specific documents and page numbers you use in your answers.
"""

def call_llm(state: AgentState) -> AgentState:
    """Function to call the LLM with the current state."""
    messages = list(state['messages'])
    messages = [SystemMessage(content=system_prompt)] + messages
    message = llm_with_tools.invoke(messages)
    return {'messages': [message]}

# LangGraph Setup
graph = StateGraph(AgentState)
tool_node = ToolNode(tools)

graph.add_node("tools", tool_node)
graph.add_node("llm", call_llm)

graph.add_conditional_edges("llm", should_continue, {True: "tools", False: END})
graph.add_edge("tools", "llm")
graph.set_entry_point("llm")

rag_agent = graph.compile()

def ascii_normalize(text: str) -> str:
    return unidecode(text)

# Chainlit UI Setup
@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="Summarize key decisions",
            message="Can you provide a brief overview of the main decisions and topics discussed in this document?",
            icon="/public/help.svg",
        ),
        cl.Starter(
            label="Find specific approvals",
            message="Are there any decisions related to budget approvals, fundings, or academic appointments? Please explain.",
            icon="/public/help.svg",
        )
    ]

@cl.on_message
async def on_message(message: cl.Message):
    normalized_text = ascii_normalize(message.content)
    msg = cl.Message(content="")
    await msg.send()

    async for event in rag_agent.astream_events(
        {"messages": [HumanMessage(content=normalized_text)]},
        version="v1",
    ):
        kind = event.get("event")
        data = event.get("data", {})

        if kind in ("on_tool_start", "on_tool_end"):
            continue

        if kind == "on_chat_model_stream":
            chunk = data.get("chunk")
            if chunk and getattr(chunk, "content", None):
                await msg.stream_token(chunk.content)

    await msg.update()