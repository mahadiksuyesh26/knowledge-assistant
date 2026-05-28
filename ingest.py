from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import re
import os
import shutil

DOCS_FOLDER= "documents"
VECTOR_DB_PATH = "vectorstore"
Rebuild_DB=True

#Load the embedding model
print("Loading the embedding model")
embedding_model= HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("Embedding model loaded")

if Rebuild_DB and os.path.exists(VECTOR_DB_PATH):
    print("Deleting existing DB..")
    shutil.rmtree(VECTOR_DB_PATH)

#Load existing DB
if os.path.exists(VECTOR_DB_PATH):
    print("Loading existing Database")
    vector_store=Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embedding_model
    )
#Create a new DB
else:
    print("Creating a new DB")
    word_files=[]
    for f in os.listdir(DOCS_FOLDER):
        if f.endswith('.docx'):
            word_files.append(f)
    print(f"Files Found {len(word_files)}")

    all_documents=[]
    for file in word_files:
        file_path=os.path.join(DOCS_FOLDER,file)
        loader=Docx2txtLoader(file_path)
        docs=loader.load()
        for doc in docs:
            all_documents.append(doc)
        print(f"Files Loaded{file}")
    
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200,length_function=len)
    clean_documents=[]
    for doc in all_documents:
        text=doc.page_content
        text=re.sub(r'Fig\s*\d+\.\d+[^\n]*', '', text)
        doc.page_content=text
        clean_documents.append(doc)
    
    chunks=text_splitter.split_documents(clean_documents)
    print(f"Total chunks Created{len(chunks)}")

    #Create Vector DB
    vector_store=Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=VECTOR_DB_PATH
    )
    print(f"Vector DB Created")


