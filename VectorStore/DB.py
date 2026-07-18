from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma


load_dotenv()

# Load PDF
loader = PyPDFLoader("Document loader/Cookbook.pdf")
docs = loader.load()

# Split the document into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

print(f"Number of chunks: {len(chunks)}")

# Mistral Embedding Model
embedding_model = MistralAIEmbeddings(
    model="mistral-embed"
)

# Create Chroma Vector Store
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

print("Vector Store created successfully!")
print(f"Total vectors stored: {vector_store._collection.count()}")