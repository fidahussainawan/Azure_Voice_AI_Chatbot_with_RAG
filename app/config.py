"""
Configuration Management for Voice ChatBot
Handles environment variables and application settings
"""

import os
from typing import Optional
from pydantic import BaseSettings, Field
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Settings(BaseSettings):
    """Application settings from environment variables"""
    
    # Azure Speech Services
    AZURE_SPEECH_KEY: str = Field(..., env="AZURE_SPEECH_KEY")
    AZURE_SPEECH_REGION: str = Field(..., env="AZURE_SPEECH_REGION")
    
    # OpenRouter API
    OPENROUTER_API_KEY: str = Field(..., env="OPENROUTER_API_KEY")
    OPENROUTER_BASE_URL: str = Field(
        default="https://openrouter.ai/api/v1",
        env="OPENROUTER_BASE_URL"
    )
    
    # Default LLM Model (can be changed via OpenRouter)
    DEFAULT_LLM_MODEL: str = Field(
        default="openai/gpt-3.5-turbo",
        env="DEFAULT_LLM_MODEL"
    )
    
    # Application Settings
    HOST: str = Field(default="0.0.0.0", env="HOST")
    PORT: int = Field(default=8000, env="PORT")
    DEBUG: bool = Field(default=True, env="DEBUG")
    
    # RAG Settings
    CHUNK_SIZE: int = Field(default=1000, env="CHUNK_SIZE")
    CHUNK_OVERLAP: int = Field(default=200, env="CHUNK_OVERLAP")
    MAX_TOKENS_PER_CHUNK: int = Field(default=500, env="MAX_TOKENS_PER_CHUNK")
    
    # Vector Database Settings
    CHROMA_DB_PATH: str = Field(default="./data/chroma_db", env="CHROMA_DB_PATH")
    EMBEDDING_MODEL: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        env="EMBEDDING_MODEL"
    )
    
    # Speech Settings
    SPEECH_LANGUAGE: str = Field(default="en-US", env="SPEECH_LANGUAGE")
    SPEECH_VOICE: str = Field(default="en-US-AriaNeural", env="SPEECH_VOICE")
    AUDIO_FORMAT: str = Field(default="wav", env="AUDIO_FORMAT")
    SAMPLE_RATE: int = Field(default=16000, env="SAMPLE_RATE")
    
    # Conversation Settings
    MAX_CONVERSATION_HISTORY: int = Field(default=50, env="MAX_CONVERSATION_HISTORY")
    CONVERSATION_TIMEOUT: int = Field(default=3600, env="CONVERSATION_TIMEOUT")  # 1 hour
    
    # File Upload Settings
    MAX_FILE_SIZE_MB: int = Field(default=10, env="MAX_FILE_SIZE_MB")
    ALLOWED_EXTENSIONS: list = Field(
        default=[".txt", ".pdf", ".docx", ".md"],
        env="ALLOWED_EXTENSIONS"
    )
    
    # Logging Settings
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")
    LOG_FORMAT: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        env="LOG_FORMAT"
    )
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Global settings instance
settings = Settings()

# Validation functions
def validate_azure_config() -> bool:
    """Validate Azure Speech Services configuration"""
    return bool(settings.AZURE_SPEECH_KEY and settings.AZURE_SPEECH_REGION)

def validate_openrouter_config() -> bool:
    """Validate OpenRouter API configuration"""
    return bool(settings.OPENROUTER_API_KEY)

def validate_all_configs() -> dict:
    """Validate all required configurations"""
    return {
        "azure_speech": validate_azure_config(),
        "openrouter": validate_openrouter_config(),
        "chroma_db_path": os.path.exists(os.path.dirname(settings.CHROMA_DB_PATH))
    }

# Azure Speech Service Configuration
AZURE_SPEECH_CONFIG = {
    "subscription_key": settings.AZURE_SPEECH_KEY,
    "region": settings.AZURE_SPEECH_REGION,
    "language": settings.SPEECH_LANGUAGE,
    "voice": settings.SPEECH_VOICE
}

# OpenRouter Configuration
OPENROUTER_CONFIG = {
    "api_key": settings.OPENROUTER_API_KEY,
    "base_url": settings.OPENROUTER_BASE_URL,
    "default_model": settings.DEFAULT_LLM_MODEL
}

# RAG Configuration
RAG_CONFIG = {
    "chunk_size": settings.CHUNK_SIZE,
    "chunk_overlap": settings.CHUNK_OVERLAP,
    "max_tokens_per_chunk": settings.MAX_TOKENS_PER_CHUNK,
    "embedding_model": settings.EMBEDDING_MODEL,
    "chroma_db_path": settings.CHROMA_DB_PATH
}

# Available LLM Models through OpenRouter
AVAILABLE_LLM_MODELS = {
    "openai": {
        "gpt-4": "openai/gpt-4",
        "gpt-4-turbo": "openai/gpt-4-turbo",
        "gpt-3.5-turbo": "openai/gpt-3.5-turbo"
    },
    "anthropic": {
        "claude-3-sonnet": "anthropic/claude-3-sonnet",
        "claude-3-haiku": "anthropic/claude-3-haiku"
    },
    "google": {
        "gemini-pro": "google/gemini-pro",
        "palm-2": "google/palm-2"
    },
    "meta": {
        "llama-2-70b": "meta-llama/llama-2-70b-chat",
        "codellama": "meta-llama/codellama-34b-instruct"
    }
}

# Azure Speech Voices
AVAILABLE_VOICES = {
    "en-US": [
        "en-US-AriaNeural",
        "en-US-JennyNeural", 
        "en-US-GuyNeural",
        "en-US-DavisNeural",
        "en-US-AmberNeural"
    ],
    "en-GB": [
        "en-GB-SoniaNeural",
        "en-GB-RyanNeural",
        "en-GB-LibbyNeural"
    ],
    "es-US": [
        "es-US-AlonsoNeural",
        "es-US-PalomaNeural"
    ]
}

def get_config_summary() -> dict:
    """Get a summary of current configuration"""
    return {
        "azure_speech_region": settings.AZURE_SPEECH_REGION,
        "default_llm_model": settings.DEFAULT_LLM_MODEL,
        "speech_language": settings.SPEECH_LANGUAGE,
        "speech_voice": settings.SPEECH_VOICE,
        "chunk_size": settings.CHUNK_SIZE,
        "max_conversation_history": settings.MAX_CONVERSATION_HISTORY,
        "debug_mode": settings.DEBUG
    }