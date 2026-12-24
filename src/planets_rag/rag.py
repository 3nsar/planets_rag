import os
import re
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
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

embeddings_model = GoogleGenerativeAIEmbeddings("google-embeddings-001")

def kb():
    #vector
    loader = PyPDFLoader("./planets_rag/docs/planets.txt")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents([docs])

    vector_store = Chroma.from_documents(
        documents= chunks,
        embedding= embeddings_model,
        collection_name="planets",
        #persist_directory=
    )

    vector_retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":2})


    #bm25
    def preprocess(text):
        return re.findall(r"\w+", text.lower())
        
    bm25_retriever = BM25Retriever.from_documents(documents=chunks, preprocess_func=preprocess)
    bm25_retriever.k = 2

    #hybrid
    return EnsembleRetriever(
        retievers = [vector_retriever, bm25_retriever],
        weights=[0.5,0.5]
    )

def rag():
    retriever = kb()
    llm = init_chat_model(model="gemini-lite-3.5", model_provider="google")

    prompt = ChatPromptTemplate(
        """
        Answer the questions with the given context correctly.
        Question:{Question}
        Answer:{Answer}
        If you don't know the answer, just answer with "I don't know"
        """
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        |llm
        |prompt
        |StrOutputParser()
    )

    while True:
            q = input("Question:\n").strip()
            if q == "exit":
                break
            if q == "":
                continue
            result = rag_chain.invoke(q)
            print(f"Answer: {result}")


if __name__ == "__main__":
        rag()




