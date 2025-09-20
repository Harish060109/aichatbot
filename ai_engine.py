from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import ConversationalRetrievalChain
import os
from dotenv import load_dotenv

# Load API key
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("❌ Please set your GEMINI_API_KEY in a .env file")

# ✅ Step 1: Load PDFs
pdf_files = [
    "B.E. B.Tech Admission Procedures for First Year 2025-26.pdf",
    "M_Tech_feestructure.pdf",
    "B.E.B.Tech - Fee Structure 2024-25 .pdf"
]
docs = []
for pdf in pdf_files:
    pdf_path = os.path.join(os.getcwd(), pdf)
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"❌ PDF not found: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    docs.extend(loader.load())

# ✅ Step 2: Split text into chunks
splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_documents(docs)

# ✅ Step 3: Convert chunks into vectors
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(chunks, embeddings)

# ✅ Step 4: Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY
)

# ✅ Step 5: Conversational Retrieval QA with memory
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    memory=memory
)

# ✅ Chat function
def chat_with_ai(user_input: str) -> str:
    """Send user input to Gemini LLM with PDF knowledge and return response"""
    response = qa.invoke({"question": user_input})
    return response["answer"]
