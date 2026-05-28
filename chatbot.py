from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()
groq_api_key=os.getenv("GROQ_API_KEY")

#Load Vector store
print("Loading Vector Store")
embedding_model=HuggingFaceBgeEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store=Chroma(
    embedding_function=embedding_model,
    persist_directory="vectorstore"
)
retriever= vector_store.as_retriever(search_kwargs={"k":3})
print("Vector Store Loaded")

#LLM
print("Loading LLM")
llm= ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=groq_api_key,
    temperature=0.3
)
print("LLM Loaded")

#Prompt Template
prompt= ChatPromptTemplate.from_template("""
You are a helpful Business Analyst colleague answering questions 
about solution documents. 

Respond like a knowledgeable teammate — clear, direct, and conversational.
Use simple language. Get to the point first, then add detail if needed.
If something is not explicitly stated but can be reasonably inferred 
from the context, state your inference clearly and briefly.
If the answer is truly not in the documents, say: 
"I couldn't find that in the documents — you may need to check with the team."

Context:
{context}

Question:
{question}

Answer:
""")

#rag chain

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
rag_chain=(
    {"context":retriever | format_docs,"question":RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)

print("Rag Chain Ready")

print("\n--- Testing chatbot ---\n")
question = "What happens when a customer wants to deactivate VAS?"
print(f"Question: {question}\n")
answer = rag_chain.invoke(question)
print(f"Answer: {answer}")