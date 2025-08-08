from fastapi import FastAPI, HTTPException, Depends, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from typing import List, Dict, Any
import os
import logging
from datetime import datetime
import io
import requests
from urllib.parse import urlparse

# Document processing imports
import PyPDF2
from docx import Document
import email

# ML, Vector DB, and Framework imports
import pinecone
from pinecone import Pinecone, ServerlessSpec
from langchain_google_genai import ChatGoogleGenerativeAI
from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool
from langchain import hub

# Configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- API Keys and Endpoint Configuration ---
PINECONE_API_KEY = "pcsk_5UvtgC_7T6NSw7oxWeCJJcUVwwuUzr87mfxgCJ6Xj6CqtqZoJ8TFEtP7ZEbPx8iF9FAmtT"
GOOGLE_API_KEY = "AIzaSyCXdOdPelNzcchNIVUJztTCq026jxdwI1U" # Set your Google AI Studio Key
VALID_API_TOKEN = "6e909c5ba93f69e89ea976530714bcc56cb1452b771c8e4937484bcd30016599"
PINECONE_INDEX_NAME = "insurance-docs-llamaindex"

# Initialize FastAPI app
app = FastAPI(
    title="Insurance Analysis API (LangChain + LlamaIndex + Gemini)",
    description="Advanced RAG pipeline using modern LangChain Agents, LlamaIndex, and Gemini for document analysis.",
    version="2.2.2" # Updated version
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Pydantic models
class DocumentRequest(BaseModel):
    documents: str = Field(..., description="URL to the document")
    questions: List[str] = Field(..., description="List of questions to answer")

class DocumentResponse(BaseModel):
    answers: List[str] = Field(..., description="Answers to the questions")

# Global variables
pinecone_client = None
index = None
llm = None
embed_model = None

# Initialize models and services
def initialize_services():
    global pinecone_client, index, llm, embed_model
    
    try:
        if not GOOGLE_API_KEY or GOOGLE_API_KEY == "YOUR_GOOGLE_API_KEY":
            raise ValueError("GOOGLE_API_KEY environment variable not set.")

        logger.info("Initializing Gemini LLM...")
        # --- FIXED: Updated model name to the correct version ---
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", google_api_key=GOOGLE_API_KEY)

        logger.info("Loading embedding model...")
        embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # Set up LlamaIndex global settings
        Settings.llm = llm
        Settings.embed_model = embed_model
        
        logger.info("Initializing Pinecone...")
        pinecone_client = Pinecone(api_key=PINECONE_API_KEY)
        
        if PINECONE_INDEX_NAME not in pinecone_client.list_indexes().names():
            pinecone_client.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=384, # Dimension for all-MiniLM-L6-v2
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
        index = pinecone_client.Index(PINECONE_INDEX_NAME)
        logger.info("All services initialized successfully!")
        
    except Exception as e:
        logger.error(f"Error initializing services: {str(e)}")
        raise

# Document Processors
class DocumentProcessor:
    @staticmethod
    def process_pdf(content: bytes) -> str:
        text = ""
        reader = PyPDF2.PdfReader(io.BytesIO(content))
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
        return text

    @staticmethod
    def process_docx(content: bytes) -> str:
        text = ""
        doc = Document(io.BytesIO(content))
        for para in doc.paragraphs:
            text += para.text + "\n"
        return text

    @staticmethod
    def process_email(content: bytes) -> str:
        msg = email.message_from_bytes(content)
        text = ""
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    text += part.get_payload(decode=True).decode()
        else:
            text = msg.get_payload(decode=True).decode()
        return text
    
    @staticmethod
    def process_txt(content: bytes) -> str:
        return content.decode('utf-8')

# --- Updated Pipeline using Modern LangChain and LlamaIndex ---
class RAGPipeline:
    def __init__(self, document_text: str, document_id: str):
        self.document_text = document_text
        self.document_id = document_id
        self.agent_executor = self._create_agent()

    def _create_agent(self):
        """Creates a modern LangChain agent with a LlamaIndex query engine as a tool."""
        logger.info("Setting up LlamaIndex query engine...")
        
        chunks = self._chunk_text(self.document_text)
        vectors_to_upsert = []
        for i, chunk in enumerate(chunks):
            embedding = Settings.embed_model.get_text_embedding(chunk)
            vector_id = f"{self.document_id}_chunk_{i}"
            metadata = {"document_id": self.document_id, "text": chunk}
            vectors_to_upsert.append({"id": vector_id, "values": embedding, "metadata": metadata})
        
        index.upsert(vectors=vectors_to_upsert, namespace=self.document_id)
        logger.info(f"Stored {len(chunks)} chunks in Pinecone under namespace '{self.document_id}'")

        vector_store = PineconeVectorStore(pinecone_index=index, namespace=self.document_id)
        llama_index_obj = VectorStoreIndex.from_vector_store(vector_store)
        query_engine = llama_index_obj.as_query_engine(similarity_top_k=5)

        # Wrap the query engine in a standard LangChain Tool
        query_engine_tool = Tool(
            name="insurance_policy_analyzer",
            func=lambda q: query_engine.query(q).response,
            description="Use this tool to answer any questions about the provided insurance policy document."
        )

        logger.info("Initializing modern LangChain agent...")
        prompt = hub.pull("hwchase17/react")
        
        agent = create_react_agent(llm, [query_engine_tool], prompt)
        
        agent_executor = AgentExecutor(agent=agent, tools=[query_engine_tool], verbose=True, handle_parsing_errors=True)
        return agent_executor

    async def process_questions(self, questions: List[str]) -> List[str]:
        answers = []
        for question in questions:
            try:
                logger.info(f"Agent processing question: {question}")
                prompt = f"""
                You are an expert insurance analyst. Your task is to answer the following question based ONLY on the context provided by your tool.
                Do not use any prior knowledge. If the information is not in the document, state that clearly.
                Question: "{question}"
                """
                result = await self.agent_executor.ainvoke({"input": prompt})
                answers.append(result.get('output', 'No answer found.'))
            except Exception as e:
                error_message = f"Error processing question '{question}': {str(e)}"
                logger.error(error_message)
                answers.append(error_message)
        return answers
    
    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 150) -> List[str]:
        """Simple text chunking function."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start += chunk_size - overlap
        return chunks

# Authentication
async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if credentials.credentials != VALID_API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid authentication token")

# Helper functions
async def download_document(url: str) -> bytes:
    response = requests.get(url)
    response.raise_for_status()
    return response.content

def get_file_type(url: str) -> str:
    """Determine file type from URL path, ignoring query parameters."""
    parsed_url = urlparse(url)
    path = parsed_url.path.lower()
    
    if path.endswith('.pdf'): return 'pdf'
    if path.endswith('.docx'): return 'docx'
    if path.endswith('.txt'): return 'txt'
    if path.endswith('.eml') or 'email' in path: return 'email'
    return 'unknown'

# API Routes
@app.on_event("startup")
async def startup_event():
    initialize_services()

@app.get("/")
async def root():
    return {"message": "Insurance Analysis API (LangChain + LlamaIndex + Gemini) is running"}

@app.post("/hackrx/run", response_model=DocumentResponse)
async def analyze_document(request: DocumentRequest, token: str = Depends(verify_token)):
    try:
        logger.info(f"Processing request for document: {request.documents}")
        document_content = await download_document(request.documents)
        file_type = get_file_type(request.documents)
        
        processor = DocumentProcessor()
        text = ""
        if file_type == 'pdf':
            text = processor.process_pdf(document_content)
        elif file_type == 'docx':
            text = processor.process_docx(document_content)
        elif file_type == 'email':
            text = processor.process_email(document_content)
        elif file_type == 'txt':
            text = processor.process_txt(document_content)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type for URL: {request.documents}")
        
        document_id = f"doc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        pipeline = RAGPipeline(document_text=text, document_id=document_id)
        answers = await pipeline.process_questions(request.questions)
        
        logger.info("Successfully processed all questions.")
        return DocumentResponse(answers=answers)
    
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        logger.error(f"An unexpected error occurred in /hackrx/run: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
