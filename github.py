import os
import time
import tempfile
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_ollama import OllamaLLM
from langchain_groq import ChatGroq

from langchain.agents import initialize_agent, Tool, AgentExecutor
from langchain.agents.agent_types import AgentType
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools.arxiv.tool import ArxivQueryRun

load_dotenv()

st.set_page_config("GenAI Research Suite", layout="wide")
st.title("GenAI Research Suite")

llm_choice = st.sidebar.radio("LLM", ["Ollama", "Groq"])
groq_key = None
if llm_choice == "Groq":
    groq_key = st.sidebar.text_input("Groq API Key", type="password")

session_id = st.sidebar.text_input("Session ID", "session_1")

def get_llm():
    if llm_choice == "Ollama":
        return OllamaLLM(model="llama3.1:latest")
    return ChatGroq(groq_api_key=groq_key, model_name="Llama3-8b-8192")

llm = get_llm()

uploaded_files = st.sidebar.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

if "vectors" not in st.session_state:
    st.session_state.vectors = None

def build_vector_db(files):
    docs = []
    tmp = tempfile.mkdtemp()
    for f in files:
        path = Path(tmp) / f.name
        path.write_bytes(f.getvalue())
        docs += PyPDFLoader(str(path)).load()
    docs = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_documents(docs, embeddings)

if st.sidebar.button("Build Vector DB"):
    st.session_state.vectors = build_vector_db(uploaded_files)

if "history_store" not in st.session_state:
    st.session_state.history_store = {}

def get_session_history(sid: str) -> BaseChatMessageHistory:
    if sid not in st.session_state.history_store:
        st.session_state.history_store[sid] = ChatMessageHistory()
    return st.session_state.history_store[sid]

def build_rag_chain(llm, vectordb):
    retriever = vectordb.as_retriever()
    contextualize = ChatPromptTemplate.from_messages([
        ("system", "Rewrite the question into a standalone query."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])
    retriever = create_history_aware_retriever(llm, retriever, contextualize)
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer using only the provided context.\n\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])
    doc_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(retriever, doc_chain)

def build_agent(llm):
    tools = [
        Tool(
            name="DuckDuckGo",
            func=DuckDuckGoSearchRun().run,
            description="Search the web for recent and general information"
        ),
        Tool(
            name="Wikipedia",
            func=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper()).run,
            description="Retrieve structured encyclopedic knowledge"
        ),
        Tool(
            name="ArXiv",
            func=ArxivQueryRun().run,
            description="Search academic and research papers"
        )
    ]

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        handle_parsing_errors=True
    )

    return AgentExecutor.from_agent_and_tools(
        agent=agent.agent,
        tools=tools,
        handle_parsing_errors=True,
        verbose=True
    )

agent = build_agent(llm)

tab1, tab2 = st.tabs(["PDF RAG", "Research Agent"])

with tab1:
    q = st.text_input("Ask about your documents")
    if q and st.session_state.vectors:
        chain = build_rag_chain(llm, st.session_state.vectors)
        rag = RunnableWithMessageHistory(
            chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )
        out = rag.invoke({"input": q}, config={"configurable": {"session_id": session_id}})
        st.write(out["answer"])

with tab2:
    rq = st.text_area("Research topic")
    if st.button("Run Agent"):
        result = agent.invoke({"input": rq})
        st.write(result["output"])