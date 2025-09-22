# vector search is db; it's gonna be hosted locally in our computer using chromaDB

# look up for relevant information

# so model give contextually relevant responses


from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document # for creating document
import os
import pandas as pd

df = pd.read_csv("datasets/realistic_restaurant_reviews.csv")

embeddings_func = OllamaEmbeddings(model="embeddinggemma")

db_location = "./chrome_langchain_db" # folder where we are going to store db
add_documents = not os.path.exists(db_location)

if add_documents:  # check if docs already exists
    documents = []
    ids = []

    for i, row in df.iterrows():
        document = Document(
            page_content=row["Title"] + " " + row["Review"],
            metadata={"rating":row["Rating"], "date": row["Date"]},
            id=str(i)
            )
        ids.append(str(i)) # - ?
        documents.append(document)

vector_store = Chroma(
    collection_name="restaurant_reviews",
    persist_directory=db_location,
    embedding_function=embeddings_func
)

if add_documents:
    vector_store.add_documents(documents=documents, id=ids)

retriever = vector_store.as_retriever(
    search_kwargs={"k":5}
)
