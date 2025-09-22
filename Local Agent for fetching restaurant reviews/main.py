from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
import streamlit as st
from vector import retriever

# initializing the local model
model = OllamaLLM(model='gemma3:1b')

# template footprint
template= """
You are an expert in answering questions about pizza restraunts
Here are some relevant {reviews}

Here is the question to answer {question}
"""

# creating a prompt out of template
prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model


st.header("Local QA Agent For Restaraunt Reviews")
question = st.text_input("Ask your question (q to quit): ")
if st.button("Generate ➡️"):
    reviews = retriever.invoke(question)

    result = chain.invoke({"reviews": reviews, "question": question})

    st.markdown(result)