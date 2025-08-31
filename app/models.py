"""
Pydantic Models for Voice ChatBot API
Data validation and serialization models
"""

from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum

class MessageType(str, Enum):
    """Message types in the conversation"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"

class ChatMessage(BaseModel):
    """Individual chat message model"""
    id: str = Field(..., description="Unique message identifier")
    content: str = Field(..., description="Message content")
    message_type: MessageType = Field(..., description="Type of message")
    timestamp: datetime = Field(default_factory=datetime.now, description="Message timestamp")
    audio_url: Optional[str] = Field(None, description="URL to audio file if available")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional message metadata")

class ConversationResponse(BaseModel):
    """Response from the conversation service"""
    message_id: str = Field(..., description="Response message ID")
    transcribed_text: Optional[str] = Field(None, description="User's transcribed speech")
    response_text: str = Field(..., description="AI assistant response text")
    audio_url: Optional[str] = Field(None, description="URL to response audio")
    processing_time: float = Field(..., description="Processing time in seconds")
    sources: List[str] = Field(default_factory=list, description="RAG sources used")
    confidence: Optional[float] = Field(None, description="Speech recognition confidence")
    timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")

class UploadedFile(BaseModel):
    """Information about an uploaded file"""
    filename: str = Field(..., description="Original filename")
    document_id: str = Field(..., description="Generated document ID")
    size: int = Field(..., description="File size in bytes")
    content_type: str = Field(..., description="MIME type of the file")
    upload_time: datetime = Field(default_factory=datetime.now, description="Upload timestamp")

class UploadResponse(BaseModel):
    """Response from document upload"""
    success: bool = Field(..., description="Whether upload was successful")
    message: str = Field(..., description="Response message")
    files: List[UploadedFile] = Field(default_factory=list, description="Information about uploaded files")

class SpeechConfig(BaseModel):
    """Speech service configuration"""
    language: str = Field(default="en-US", description="Speech recognition language")
    voice: str = Field(default="en-US-AriaNeural", description="Text-to-speech voice")
    speech_rate: str = Field(default="medium", description="Speech rate")
    pitch: str = Field(default="medium", description="Speech pitch")

class LLMConfig(BaseModel):
    """LLM service configuration"""
    model: str = Field(default="openai/gpt-3.5-turbo", description="LLM model to use")
    temperature: float = Field(default=0.7, description="Response creativity (0-1)")
    max_tokens: int = Field(default=1000, description="Maximum response tokens")
    top_p: float = Field(default=0.9, description="Top-p sampling parameter")

class RAGConfig(BaseModel):
    """RAG system configuration"""
    chunk_size: int = Field(default=1000, description="Text chunk size")
    chunk_overlap: int = Field(default=200, description="Overlap between chunks")
    max_chunks: int = Field(default=5, description="Maximum chunks to retrieve")
    similarity_threshold: float = Field(default=0.7, description="Minimum similarity score")

class ConversationSettings(BaseModel):
    """Complete conversation settings"""
    speech_config: SpeechConfig = Field(default_factory=SpeechConfig)
    llm_config: LLMConfig = Field(default_factory=LLMConfig)
    rag_config: RAGConfig = Field(default_factory=RAGConfig)
    max_history: int = Field(default=50, description="Maximum conversation history")

class AudioProcessingRequest(BaseModel):
    """Request for audio processing"""
    audio_format: str = Field(default="wav", description="Audio format")
    sample_rate: int = Field(default=16000, description="Audio sample rate")
    channels: int = Field(default=1, description="Number of audio channels")

class AudioProcessingResponse(BaseModel):
    """Response from audio processing"""
    transcribed_text: str = Field(..., description="Transcribed text from audio")
    confidence: float = Field(..., description="Transcription confidence score")
    duration: float = Field(..., description="Audio duration in seconds")
    language_detected: Optional[str] = Field(None, description="Detected language")

class DocumentChunk(BaseModel):
    """Individual document chunk for RAG"""
    id: str = Field(..., description="Chunk identifier")
    content: str = Field(..., description="Chunk content")
    source_document: str = Field(..., description="Source document filename")
    chunk_index: int = Field(..., description="Index of chunk in document")
    embedding: Optional[List[float]] = Field(None, description="Embedding vector")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Chunk metadata")

class RAGResponse(BaseModel):
    """Response from RAG system"""
    answer: str = Field(..., description="Generated answer")
    sources: List[DocumentChunk] = Field(..., description="Source chunks used")
    relevance_scores: List[float] = Field(..., description="Relevance scores for each source")
    query: str = Field(..., description="Original query")

class HealthStatus(BaseModel):
    """System health status"""
    status: str = Field(..., description="Overall system status")
    services: Dict[str, bool] = Field(..., description="Individual service status")
    timestamp: datetime = Field(default_factory=datetime.now, description="Health check timestamp")
    uptime: Optional[float] = Field(None, description="System uptime in seconds")

class ErrorResponse(BaseModel):
    """Error response model"""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
    timestamp: datetime = Field(default_factory=datetime.now, description="Error timestamp")

class ConversationHistory(BaseModel):
    """Complete conversation history"""
    session_id: str = Field(..., description="Conversation session ID")
    messages: List[ChatMessage] = Field(..., description="All messages in conversation")
    started_at: datetime = Field(..., description="Conversation start time")
    last_activity: datetime = Field(..., description="Last activity timestamp")
    total_messages: int = Field(..., description="Total number of messages")

class SystemStats(BaseModel):
    """System statistics and metrics"""
    total_conversations: int = Field(default=0, description="Total conversations handled")
    total_messages: int = Field(default=0, description="Total messages processed")
    average_response_time: float = Field(default=0.0, description="Average response time")
    active_sessions: int = Field(default=0, description="Current active sessions")
    documents_in_knowledge_base: int = Field(default=0, description="Documents in RAG system")

# Configuration validation models
class ConfigValidation(BaseModel):
    """Configuration validation results"""
    is_valid: bool = Field(..., description="Whether configuration is valid")
    missing_configs: List[str] = Field(default_factory=list, description="Missing configuration items")
    warnings: List[str] = Field(default_factory=list, description="Configuration warnings")
    recommendations: List[str] = Field(default_factory=list, description="Configuration recommendations")

# WebSocket message models for real-time communication
class WebSocketMessage(BaseModel):
    """WebSocket message format"""
    type: str = Field(..., description="Message type")
    data: Dict[str, Any] = Field(..., description="Message data")
    timestamp: datetime = Field(default_factory=datetime.now, description="Message timestamp")

class VoiceActivityMessage(WebSocketMessage):
    """Voice activity detection message"""
    type: str = Field(default="voice_activity", description="Message type")
    is_speaking: bool = Field(..., description="Whether user is speaking")
    volume_level: float = Field(..., description="Audio volume level")

class TranscriptionMessage(WebSocketMessage):
    """Real-time transcription message"""
    type: str = Field(default="transcription", description="Message type")
    partial_text: str = Field(..., description="Partial transcription")
    is_final: bool = Field(..., description="Whether transcription is final")
    confidence: float = Field(..., description="Transcription confidence")