"""
RAG System implementation using LangChain and ChromaDB
"""
import os
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import logging

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain_community.document_loaders import (
    TextLoader,
    PDFLoader,
    DirectoryLoader
)

from config import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGSystem:
    """
    A complete RAG system for document question answering
    """
    
    def __init__(
        self,
        embedding_model: Optional[str] = None,
        llm_model: Optional[str] = None,
        temperature: Optional[float] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        retriever_k: Optional[int] = None
    ):
        """
        Initialize the RAG system
        
        Args:
            embedding_model: Name of the embedding model to use
            llm_model: Name of the LLM model to use
            temperature: Temperature for LLM generation
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            retriever_k: Number of documents to retrieve
        """
        # Validate API keys
        config.validate_api_keys()
        
        # Set parameters
        self.embedding_model = embedding_model or config.embedding_model
        self.llm_model = llm_model or config.llm_model
        self.temperature = temperature or config.temperature
        self.chunk_size = chunk_size or config.chunk_size
        self.chunk_overlap = chunk_overlap or config.chunk_overlap
        self.retriever_k = retriever_k or config.retriever_k
        
        # Initialize components
        self.embeddings = OpenAIEmbeddings(
            model=self.embedding_model,
            openai_api_key=config.openai_api_key
        )
        
        self.llm = ChatOpenAI(
            model=self.llm_model,
            temperature=self.temperature,
            openai_api_key=config.openai_api_key
        )
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        self.vectorstore = None
        self.qa_chain = None
        
        # Create custom prompt template
        self.prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Always include the source of your information when possible.

Context:
{context}

Question: {question}

Answer: """
        
        self.PROMPT = PromptTemplate(
            template=self.prompt_template,
            input_variables=["context", "question"]
        )
    
    def load_documents(self, source: str) -> List[Document]:
        """
        Load documents from a file or directory
        
        Args:
            source: Path to file or directory
            
        Returns:
            List of loaded documents
        """
        source_path = Path(source)
        
        if not source_path.exists():
            raise FileNotFoundError(f"Source path {source} does not exist")
        
        documents = []
        
        if source_path.is_file():
            # Load single file
            if source_path.suffix == '.pdf':
                loader = PDFLoader(str(source_path))
            elif source_path.suffix in ['.txt', '.md']:
                loader = TextLoader(str(source_path))
            else:
                raise ValueError(f"Unsupported file type: {source_path.suffix}")
            
            documents = loader.load()
            
        elif source_path.is_dir():
            # Load all supported files from directory
            # Load text files
            txt_loader = DirectoryLoader(
                str(source_path),
                glob="**/*.txt",
                loader_cls=TextLoader
            )
            documents.extend(txt_loader.load())
            
            # Load PDF files
            pdf_loader = DirectoryLoader(
                str(source_path),
                glob="**/*.pdf",
                loader_cls=PDFLoader
            )
            documents.extend(pdf_loader.load())
            
            # Load markdown files
            md_loader = DirectoryLoader(
                str(source_path),
                glob="**/*.md",
                loader_cls=TextLoader
            )
            documents.extend(md_loader.load())
        
        logger.info(f"Loaded {len(documents)} documents from {source}")
        return documents
    
    def process_documents(self, documents: List[Document]) -> List[Document]:
        """
        Process documents by splitting them into chunks
        
        Args:
            documents: List of documents to process
            
        Returns:
            List of processed document chunks
        """
        chunks = self.text_splitter.split_documents(documents)
        logger.info(f"Split documents into {len(chunks)} chunks")
        return chunks
    
    def create_vectorstore(self, chunks: List[Document]) -> Chroma:
        """
        Create or update vector store from document chunks
        
        Args:
            chunks: List of document chunks
            
        Returns:
            ChromaDB vector store
        """
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=str(config.chroma_persist_dir)
        )
        
        # Persist the vectorstore
        self.vectorstore.persist()
        logger.info(f"Created vector store with {len(chunks)} chunks")
        
        return self.vectorstore
    
    def load_vectorstore(self) -> Chroma:
        """
        Load existing vector store from disk
        
        Returns:
            ChromaDB vector store
        """
        self.vectorstore = Chroma(
            persist_directory=str(config.chroma_persist_dir),
            embedding_function=self.embeddings
        )
        logger.info("Loaded existing vector store")
        return self.vectorstore
    
    def setup_qa_chain(self):
        """
        Set up the QA chain with retriever
        """
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Load or create it first.")
        
        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": self.retriever_k}
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.PROMPT}
        )
        
        logger.info("QA chain setup complete")
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        Query the RAG system
        
        Args:
            question: Question to ask
            
        Returns:
            Dictionary containing answer and source documents
        """
        if not self.qa_chain:
            self.setup_qa_chain()
        
        result = self.qa_chain({"query": question})
        
        # Format the response
        response = {
            "question": question,
            "answer": result["result"],
            "source_documents": [
                {
                    "content": doc.page_content[:200] + "...",
                    "metadata": doc.metadata
                }
                for doc in result.get("source_documents", [])
            ]
        }
        
        return response
    
    def query_with_context(self, question: str) -> Tuple[str, List[str], str]:
        """
        Query the RAG system and return answer with context
        This method is specifically designed for evaluation frameworks
        
        Args:
            question: Question to ask
            
        Returns:
            Tuple of (answer, contexts, question)
        """
        if not self.qa_chain:
            self.setup_qa_chain()
        
        result = self.qa_chain({"query": question})
        
        answer = result["result"]
        contexts = [doc.page_content for doc in result.get("source_documents", [])]
        
        return answer, contexts, question
    
    def batch_query(self, questions: List[str]) -> List[Dict[str, Any]]:
        """
        Process multiple queries in batch
        
        Args:
            questions: List of questions
            
        Returns:
            List of responses
        """
        responses = []
        for question in questions:
            response = self.query(question)
            responses.append(response)
        
        return responses
    
    def initialize_from_documents(self, source: str):
        """
        Complete initialization from document source
        
        Args:
            source: Path to documents
        """
        # Load documents
        documents = self.load_documents(source)
        
        # Process documents
        chunks = self.process_documents(documents)
        
        # Create vector store
        self.create_vectorstore(chunks)
        
        # Setup QA chain
        self.setup_qa_chain()
        
        logger.info("RAG system initialized successfully")
    
    def reset_vectorstore(self):
        """
        Reset the vector store by deleting all data
        """
        import shutil
        if config.chroma_persist_dir.exists():
            shutil.rmtree(config.chroma_persist_dir)
            config.chroma_persist_dir.mkdir(exist_ok=True)
        
        self.vectorstore = None
        self.qa_chain = None
        logger.info("Vector store reset complete")


# Utility function for quick setup
def create_rag_system(documents_path: Optional[str] = None) -> RAGSystem:
    """
    Create and initialize a RAG system
    
    Args:
        documents_path: Optional path to documents to load
        
    Returns:
        Initialized RAG system
    """
    rag = RAGSystem()
    
    if documents_path:
        rag.initialize_from_documents(documents_path)
    elif config.chroma_persist_dir.exists() and any(config.chroma_persist_dir.iterdir()):
        # Load existing vector store if it exists
        rag.load_vectorstore()
        rag.setup_qa_chain()
    
    return rag
