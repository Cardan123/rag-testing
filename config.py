"""
Configuration module for RAG evaluation system
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Optional

# Load environment variables
load_dotenv()

class Config(BaseModel):
    """Main configuration class"""
    
    # API Keys
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    anthropic_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    cohere_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("COHERE_API_KEY"))
    
    # Model Configuration
    embedding_model: str = Field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    llm_model: str = Field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4-turbo-preview"))
    temperature: float = Field(default_factory=lambda: float(os.getenv("TEMPERATURE", "0.7")))
    
    # Paths
    project_root: Path = Path(__file__).parent
    data_dir: Path = Field(default_factory=lambda: Path(__file__).parent / "data")
    documents_dir: Path = Field(default_factory=lambda: Path(__file__).parent / "data" / "documents")
    evaluation_dir: Path = Field(default_factory=lambda: Path(__file__).parent / "evaluation")
    results_dir: Path = Field(default_factory=lambda: Path(__file__).parent / "results")
    chroma_persist_dir: Path = Field(default_factory=lambda: Path(os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")))
    
    # Evaluation Configuration
    ragas_batch_size: int = Field(default_factory=lambda: int(os.getenv("RAGAS_BATCH_SIZE", "5")))
    deepeval_batch_size: int = Field(default_factory=lambda: int(os.getenv("DEEPEVAL_BATCH_SIZE", "5")))
    
    # RAG Configuration
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retriever_k: int = 4
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Create directories if they don't exist
        self.data_dir.mkdir(exist_ok=True)
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.evaluation_dir.mkdir(exist_ok=True)
        self.results_dir.mkdir(exist_ok=True)
        self.chroma_persist_dir.mkdir(exist_ok=True)
    
    def validate_api_keys(self) -> bool:
        """Validate that required API keys are set"""
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required. Please set it in your .env file")
        return True

# Create global config instance
config = Config()
