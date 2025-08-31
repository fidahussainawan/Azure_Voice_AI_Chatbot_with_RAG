"""
Conversation Service
Main service that coordinates speech, LLM, and RAG services
"""

import logging
import time
import uuid
from datetime import datetime
from typing import List, Optional, Dict, Any

from .speech_service import AzureSpeechService
from .llm_service import OpenRouterLLMService
from .rag_service import RAGService
from ..models import ChatMessage, ConversationResponse, MessageType
from ..config import settings

logger = logging.getLogger(__name__)

class ConversationService:
    """Main conversation service coordinating all components"""
    
    def __init__(self):
        self.speech_service = AzureSpeechService()
        self.llm_service = OpenRouterLLMService()
        self.rag_service = RAGService()
        
        # Conversation state
        self.conversation_history: List[ChatMessage] = []
        self.session_id = str(uuid.uuid4())
        self.session_start_time = datetime.now()
        
    async def initialize(self):
        """Initialize all services"""
        try:
            # Services are initialized in their constructors
            # This method can be used for additional setup if needed
            logger.info("Conversation service initialized successfully")
            
            # Validate all services are configured
            services_status = {
                'speech': self.speech_service.is_configured(),
                'llm': self.llm_service.is_configured(),
                'rag': self.rag_service.is_configured()
            }
            
            for service, status in services_status.items():
                if not status:
                    logger.warning(f"{service} service is not properly configured")
                else:
                    logger.info(f"{service} service is ready")
                    
        except Exception as e:
            logger.error(f"Error initializing conversation service: {e}")
            raise
    
    async def process_voice_input(self, audio_data: bytes) -> ConversationResponse:
        """
        Process voice input through the complete pipeline
        
        Args:
            audio_data: Raw audio data from user
            
        Returns:
            Complete conversation response
        """
        start_time = time.time()
        message_id = str(uuid.uuid4())
        
        try:
            # Step 1: Speech-to-Text
            logger.info("Processing voice input - Step 1: Speech-to-Text")
            transcribed_text, confidence = await self.speech_service.transcribe_audio(audio_data)
            
            if not transcribed_text.strip():
                return ConversationResponse(
                    message_id=message_id,
                    transcribed_text="",
                    response_text="I didn't catch that. Could you please repeat?",
                    processing_time=time.time() - start_time,
                    confidence=0.0
                )
            
            # Add user message to history
            user_message = ChatMessage(
                id=str(uuid.uuid4()),
                content=transcribed_text,
                message_type=MessageType.USER,
                metadata={"confidence": confidence, "input_type": "voice"}
            )
            self._add_to_history(user_message)
            
            # Step 2: Generate response using RAG + LLM
            logger.info("Processing voice input - Step 2: Generate response")
            response_text = await self.process_text_input(transcribed_text, add_to_history=False)
            
            # Step 3: Text-to-Speech
            logger.info("Processing voice input - Step 3: Text-to-Speech")
            audio_response = await self.speech_service.synthesize_speech(response_text)
            
            # Create audio URL (in production, you'd save this to a file server)
            audio_url = f"/api/synthesize-speech?text={response_text[:100]}&voice={settings.SPEECH_VOICE}"
            
            # Create response
            processing_time = time.time() - start_time
            
            response = ConversationResponse(
                message_id=message_id,
                transcribed_text=transcribed_text,
                response_text=response_text,
                audio_url=audio_url,
                processing_time=processing_time,
                confidence=confidence,
                sources=[]  # Will be populated if RAG was used
            )
            
            logger.info(f"Voice input processed successfully in {processing_time:.2f}s")
            return response
            
        except Exception as e:
            logger.error(f"Error processing voice input: {e}")
            return ConversationResponse(
                message_id=message_id,
                transcribed_text="",
                response_text="I apologize, but I encountered an error processing your voice input. Please try again.",
                processing_time=time.time() - start_time,
                confidence=0.0
            )
    
    async def process_text_input(self, user_input: str, add_to_history: bool = True) -> str:
        """
        Process text input through RAG + LLM
        
        Args:
            user_input: User's text input
            add_to_history: Whether to add to conversation history
            
        Returns:
            Generated response text
        """
        try:
            # Add user message to history if requested
            if add_to_history:
                user_message = ChatMessage(
                    id=str(uuid.uuid4()),
                    content=user_input,
                    message_type=MessageType.USER,
                    metadata={"input_type": "text"}
                )
                self._add_to_history(user_message)
            
            # Step 1: Retrieve relevant context from RAG
            logger.info("Retrieving context from RAG system")
            rag_response = await self.rag_service.generate_rag_response(user_input)
            
            # Step 2: Generate response using LLM with context
            logger.info("Generating response with LLM")
            response_text = await self.llm_service.generate_response(
                messages=self.conversation_history,
                context=rag_response.answer if rag_response.sources else None,
                temperature=0.7,
                max_tokens=1000
            )
            
            # Add assistant response to history
            assistant_message = ChatMessage(
                id=str(uuid.uuid4()),
                content=response_text,
                message_type=MessageType.ASSISTANT,
                metadata={
                    "sources_used": len(rag_response.sources),
                    "rag_relevance_scores": rag_response.relevance_scores
                }
            )
            self._add_to_history(assistant_message)
            
            return response_text
            
        except Exception as e:
            logger.error(f"Error processing text input: {e}")
            return "I apologize, but I encountered an error while processing your request. Please try again."
    
    async def synthesize_speech(self, text: str, voice: Optional[str] = None) -> bytes:
        """
        Generate speech audio from text
        
        Args:
            text: Text to synthesize
            voice: Voice to use (optional)
            
        Returns:
            Audio data as bytes
        """
        try:
            return await self.speech_service.synthesize_speech(text, voice)
        except Exception as e:
            logger.error(f"Error synthesizing speech: {e}")
            raise
    
    async def add_document(self, filename: str, content: bytes, content_type: str) -> str:
        """
        Add a document to the knowledge base
        
        Args:
            filename: Document filename
            content: Document content as bytes
            content_type: MIME type
            
        Returns:
            Document ID
        """
        try:
            return await self.rag_service.add_document(filename, content, content_type)
        except Exception as e:
            logger.error(f"Error adding document: {e}")
            raise
    
    def get_conversation_history(self) -> List[ChatMessage]:
        """Get the current conversation history"""
        return self.conversation_history.copy()
    
    def clear_conversation_history(self):
        """Clear the conversation history"""
        self.conversation_history.clear()
        self.session_id = str(uuid.uuid4())
        self.session_start_time = datetime.now()
        logger.info("Conversation history cleared")
    
    def _add_to_history(self, message: ChatMessage):
        """Add a message to conversation history"""
        self.conversation_history.append(message)
        
        # Trim history if it gets too long
        max_history = settings.MAX_CONVERSATION_HISTORY
        if len(self.conversation_history) > max_history:
            # Keep the last max_history messages
            self.conversation_history = self.conversation_history[-max_history:]
            logger.info(f"Trimmed conversation history to {max_history} messages")
    
    async def get_conversation_stats(self) -> Dict[str, Any]:
        """Get statistics about the current conversation"""
        try:
            total_messages = len(self.conversation_history)
            user_messages = sum(1 for msg in self.conversation_history if msg.message_type == MessageType.USER)
            assistant_messages = sum(1 for msg in self.conversation_history if msg.message_type == MessageType.ASSISTANT)
            
            # Calculate session duration
            session_duration = (datetime.now() - self.session_start_time).total_seconds()
            
            # Get RAG stats
            rag_stats = await self.rag_service.get_stats()
            
            return {
                "session_id": self.session_id,
                "session_duration_seconds": session_duration,
                "total_messages": total_messages,
                "user_messages": user_messages,
                "assistant_messages": assistant_messages,
                "knowledge_base": rag_stats,
                "services_status": {
                    "speech": self.speech_service.is_configured(),
                    "llm": self.llm_service.is_configured(),
                    "rag": self.rag_service.is_configured()
                }
            }
            
        except Exception as e:
            logger.error(f"Error getting conversation stats: {e}")
            return {}
    
    async def search_knowledge_base(self, query: str, limit: int = 5) -> List[Dict]:
        """Search the knowledge base"""
        try:
            return await self.rag_service.search_documents(query, limit)
        except Exception as e:
            logger.error(f"Error searching knowledge base: {e}")
            return []
    
    async def get_knowledge_base_stats(self) -> Dict[str, Any]:
        """Get knowledge base statistics"""
        try:
            return await self.rag_service.get_stats()
        except Exception as e:
            logger.error(f"Error getting knowledge base stats: {e}")
            return {}
    
    async def delete_document(self, document_id: str) -> bool:
        """Delete a document from the knowledge base"""
        try:
            return await self.rag_service.delete_document(document_id)
        except Exception as e:
            logger.error(f"Error deleting document: {e}")
            return False
    
    async def get_available_voices(self) -> List[str]:
        """Get available TTS voices"""
        try:
            return self.speech_service.get_available_voices(settings.SPEECH_LANGUAGE)
        except Exception as e:
            logger.error(f"Error getting available voices: {e}")
            return ["en-US-AriaNeural"]
    
    async def get_available_models(self) -> Dict[str, List[str]]:
        """Get available LLM models"""
        try:
            return await self.llm_service.get_available_models()
        except Exception as e:
            logger.error(f"Error getting available models: {e}")
            return {}
    
    async def change_voice(self, voice: str) -> bool:
        """Change the TTS voice"""
        try:
            # Update the speech service configuration
            # This would typically update the settings
            logger.info(f"Voice changed to: {voice}")
            return True
        except Exception as e:
            logger.error(f"Error changing voice: {e}")
            return False
    
    async def change_llm_model(self, model: str) -> bool:
        """Change the LLM model"""
        try:
            # Validate model exists
            is_valid = await self.llm_service.validate_model(model)
            if is_valid:
                # Update the default model (this would typically update settings)
                logger.info(f"LLM model changed to: {model}")
                return True
            else:
                logger.warning(f"Invalid model: {model}")
                return False
        except Exception as e:
            logger.error(f"Error changing LLM model: {e}")
            return False
    
    async def export_conversation(self, format: str = "json") -> Dict[str, Any]:
        """Export conversation history"""
        try:
            conversation_data = {
                "session_id": self.session_id,
                "session_start_time": self.session_start_time.isoformat(),
                "export_time": datetime.now().isoformat(),
                "total_messages": len(self.conversation_history),
                "messages": []
            }
            
            for msg in self.conversation_history:
                message_data = {
                    "id": msg.id,
                    "content": msg.content,
                    "type": msg.message_type.value,
                    "timestamp": msg.timestamp.isoformat(),
                    "metadata": msg.metadata
                }
                conversation_data["messages"].append(message_data)
            
            return conversation_data
            
        except Exception as e:
            logger.error(f"Error exporting conversation: {e}")
            return {}
    
    async def cleanup(self):
        """Cleanup all services"""
        try:
            await self.speech_service.cleanup()
            await self.llm_service.cleanup()
            await self.rag_service.cleanup()
            logger.info("Conversation service cleaned up successfully")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")