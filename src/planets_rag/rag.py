import os
import re
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import (
    CSVLoader,
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_community.retrievers import BM25Retriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable
from langsmith.run_trees import RunTree
import tempfile
from langsmith import Client

load_dotenv()
os.environ["LANGSMITH_TRACING"] ="true"

embeddings_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
def load_documents(path="./src/planets_rag/docs"):
    configs = [
        ("*.pdf", PyPDFLoader, {}),
        ("*.txt", TextLoader, {"encoding": "utf-8"}),
        ("*.csv", CSVLoader, {"encoding": "utf-8"}),
    ]
    docs = []
    for glob, loader_cls, kwargs in configs:
        loader = DirectoryLoader(
            path=path,
            glob=glob,
            loader_cls=loader_cls,
            loader_kwargs=kwargs,
        )
        docs.extend(loader.load())
    return doc

def kb():
    #vector
    docs = load_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    vector_store = Chroma.from_documents(
        documents= chunks,
        embedding= embeddings_model,
        collection_name="planets",
        #persist_directory=
        persist_directory=tempfile.mkdtemp(),
    )

    vector_retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":2})


    #bm25
    def preprocess(text):
        return re.findall(r"\w+", text.lower())
        
    bm25_retriever = BM25Retriever.from_documents(documents=chunks, preprocess_func=preprocess)
    bm25_retriever.k = 2

    #hybrid
    return EnsembleRetriever(
        retrievers = [vector_retriever, bm25_retriever],
        weights=[0.5,0.5]
    )

@traceable(name ="basic_chaining")
def build_rag_chain():
    retriever = kb()
    llm = init_chat_model(model="gemini-3.5-flash-lite", model_provider="google_genai")

    prompt = ChatPromptTemplate.from_template(
        """Answer the question using only the context below.
            If the context does not contain the answer, say "I don't know."
            For every claim, cite the exact source from the context and cite its document page. Do not invent sources

            Context:
            {context}

            Question: {question}
        """
    )

    def format_docs(docs) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def rag():
    rag_chain = build_rag_chain()
    print("===== RAG =====")
    while True:
        q = input("Question: ").strip()
        if q.lower() == "exit":
            break
        if q == "":
            continue
        print(f"Answer: {rag_chain.invoke(q)}\n")

if __name__ == "__main__":
    build_rag_chain()
    rag()


