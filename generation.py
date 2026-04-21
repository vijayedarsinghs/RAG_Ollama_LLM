import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_classic.chains import RetrievalQA as LangChainRetrievalQA

# 1. Load documents from a local folder
# Make sure to create a folder named 'docs' and put your files there
loader = DirectoryLoader(r"D:\#VJ\#Studies\NLP\test", glob="./*.pdf", loader_cls=PyPDFLoader)
documents = loader.load()

# 2. Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = text_splitter.split_documents(documents)

# 3. Create Embeddings (Running locally on your CPU/GPU)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 4. Create local Vector Store
vector_store = Chroma.from_documents(documents=chunks, embedding=embeddings)

# 5. Setup Ollama (Llama 3.1)
llm = OllamaLLM(model="llama3.1")

# 6. Create the Retrieval Chain
qa_chain = LangChainRetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vector_store.as_retriever()
)
iter = 1
while True:
# 7. Interactive Query
    if iter == 1:
        query = input("\n How could i help with documents ? ")
        response = qa_chain.invoke(query)
        iter += 1
    elif iter != 1:
        query = input("\n Ask another question or type 'exit' to quit: ")
        if query.lower() != "exit":
            response = qa_chain.invoke(query)
        elif query.lower() == "exit": 
            response["result"] = "No question asked."   
            print("Exiting...")
            break

    print("\n--- ANSWER ---")
    print(response["result"])
    