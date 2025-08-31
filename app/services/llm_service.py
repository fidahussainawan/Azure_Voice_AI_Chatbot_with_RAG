"""
OpenRouter LLM Service
Integrates with OpenRouter API to access multiple LLM providers
"""

import logging
import asyncio
from typing import List, Dict, Optional, Any
import httpx
import json
from datetime import datetime

from ..config import OPENROUTER_CONFIG, AVAILABLE_LLM_MODELS
from ..models import ChatMessage, MessageType

logger = logging.getLogger(__name__)

class OpenRouterLLMService:
    """OpenRouter API integration for multiple LLM providers"""
    
    def __init__(self):
        self.api_key = OPENROUTER_CONFIG["api_key"]
        self.base_url = OPENROUTER_CONFIG["base_url"]
        self.default_model = OPENROUTER_CONFIG["default_model"]
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize HTTP client for OpenRouter API"""
        try:
            self.client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "HTTP-Referer": "http://localhost:8000",
                    "X-Title": "Voice ChatBot",
                    "Content-Type": "application/json"
                },
                timeout=60.0
            )
            logger.info("OpenRouter LLM service initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize OpenRouter client: {e}")
            raise
    
    def is_configured(self) -> bool:
        """Check if the service is properly configured"""
        return bool(self.api_key and self.client)
    
    async def generate_response(
        self,
        messages: List[ChatMessage],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        context: Optional[str] = None
    ) -> str:
        """
        Generate response using OpenRouter LLM
        
        Args:
            messages: Conversation history
            model: LLM model to use (optional, uses default if not specified)
            temperature: Response creativity (0-1)
            max_tokens: Maximum response length
            context: Additional context from RAG system
            
        Returns:
            Generated response text
        """
        try:
            # Use default model if none specified
            model_to_use = model or self.default_model
            
            # Convert messages to OpenAI format
            formatted_messages = self._format_messages(messages, context)
            
            # Prepare request payload
            payload = {
                "model": model_to_use,
                "messages": formatted_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": 0.9,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
                "stream": False
            }
            
            logger.info(f"Generating response with model: {model_to_use}")
            
            # Make API request
            response = await self.client.post("/chat/completions", json=payload)
            response.raise_for_status()
            
            # Parse response
            result = response.json()
            
            if "choices" in result and len(result["choices"]) > 0:
                generated_text = result["choices"][0]["message"]["content"]
                logger.info(f"Response generated successfully: {generated_text[:100]}...")
                return generated_text.strip()
            else:
                logger.error("No choices returned from OpenRouter API")
                return "I apologize, but I'm having trouble generating a response right now."
                
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error from OpenRouter API: {e.response.status_code} - {e.response.text}")
            return "I'm experiencing connectivity issues. Please try again."
        except Exception as e:
            logger.error(f"Error generating LLM response: {e}")
            return "I apologize for the inconvenience. There was an error processing your request."
    
    async def generate_streaming_response(
        self,
        messages: List[ChatMessage],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        context: Optional[str] = None
    ):
        """
        Generate streaming response using OpenRouter LLM
        
        Args:
            messages: Conversation history
            model: LLM model to use
            temperature: Response creativity
            max_tokens: Maximum response length
            context: Additional context from RAG
            
        Yields:
            Streaming response chunks
        """
        try:
            model_to_use = model or self.default_model
            formatted_messages = self._format_messages(messages, context)
            
            payload = {
                "model": model_to_use,
                "messages": formatted_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": 0.9,
                "stream": True
            }
            
            async with self.client.stream("POST", "/chat/completions", json=payload) as response:
                response.raise_for_status()
                
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]  # Remove "data: " prefix
                        
                        if data == "[DONE]":
                            break
                        
                        try:
                            chunk = json.loads(data)
                            if "choices" in chunk and len(chunk["choices"]) > 0:
                                delta = chunk["choices"][0].get("delta", {})
                                if "content" in delta:
                                    yield delta["content"]
                        except json.JSONDecodeError:
                            continue
                            
        except Exception as e:
            logger.error(f"Error in streaming response: {e}")
            yield "I apologize, but there was an error generating the response."
    
    def _format_messages(self, messages: List[ChatMessage], context: Optional[str] = None) -> List[Dict]:
        """
        Format messages for OpenRouter API
        
        Args:
            messages: List of chat messages
            context: Additional context from RAG system
            
        Returns:
            Formatted messages for API
        """
        formatted = []
        
        # Add system message with context if provided
        if context:
            system_content = f"""You are a helpful AI assistant with access to a knowledge base. 
Use the following context to help answer questions when relevant:

Context:
{context}

Instructions:
- Provide helpful, accurate responses based on the conversation and available context
- If the context contains relevant information, use it to enhance your response
- If you don't know something, say so honestly
- Keep responses conversational and engaging
- For voice interactions, keep responses reasonably concise but informative"""
            
            formatted.append({
                "role": "system",
                "content": system_content
            })
        else:
            formatted.append({
                "role": "system",
                "content": "You are a helpful AI assistant. Provide accurate, helpful, and engaging responses. For voice interactions, keep responses conversational and reasonably concise."
            })
        
        # Add conversation messages
        for message in messages[-10:]:  # Limit to last 10 messages for context
            role = "user" if message.message_type == MessageType.USER else "assistant"
            formatted.append({
                "role": role,
                "content": message.content
            })
        
        return formatted
    
    async def get_available_models(self) -> Dict[str, List[str]]:
        """
        Get available models from OpenRouter
        
        Returns:
            Dictionary of available models by provider
        """
        try:
            response = await self.client.get("/models")
            response.raise_for_status()
            
            models_data = response.json()
            
            # Parse and categorize models
            categorized_models = {}
            
            if "data" in models_data:
                for model in models_data["data"]:
                    model_id = model.get("id", "")
                    provider = model_id.split("/")[0] if "/" in model_id else "unknown"
                    
                    if provider not in categorized_models:
                        categorized_models[provider] = []
                    
                    categorized_models[provider].append({
                        "id": model_id,
                        "name": model.get("name", model_id),
                        "description": model.get("description", ""),
                        "context_length": model.get("context_length", 0),
                        "pricing": model.get("pricing", {})
                    })
            
            return categorized_models
            
        except Exception as e:
            logger.error(f"Error fetching available models: {e}")
            return AVAILABLE_LLM_MODELS  # Return static fallback
    
    async def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text (rough approximation)
        
        Args:
            text: Text to estimate tokens for
            
        Returns:
            Estimated token count
        """
        # Rough estimation: ~4 characters per token for English
        return len(text) // 4
    
    async def validate_model(self, model: str) -> bool:
        """
        Validate if a model is available
        
        Args:
            model: Model ID to validate
            
        Returns:
            True if model is available, False otherwise
        """
        try:
            available_models = await self.get_available_models()
            
            for provider_models in available_models.values():
                for model_info in provider_models:
                    if isinstance(model_info, dict) and model_info.get("id") == model:
                        return True
                    elif isinstance(model_info, str) and model_info == model:
                        return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error validating model: {e}")
            return False
    
    async def get_model_info(self, model: str) -> Optional[Dict]:
        """
        Get information about a specific model
        
        Args:
            model: Model ID to get info for
            
        Returns:
            Model information dictionary or None
        """
        try:
            available_models = await self.get_available_models()
            
            for provider_models in available_models.values():
                for model_info in provider_models:
                    if isinstance(model_info, dict) and model_info.get("id") == model:
                        return model_info
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting model info: {e}")
            return None
    
    def create_enhanced_prompt(self, user_input: str, context: str, conversation_history: List[ChatMessage]) -> str:
        """
        Create an enhanced prompt with context and history
        
        Args:
            user_input: Current user input
            context: RAG context
            conversation_history: Previous conversation
            
        Returns:
            Enhanced prompt string
        """
        # Build conversation context
        history_text = ""
        for msg in conversation_history[-5:]:  # Last 5 messages
            role = "User" if msg.message_type == MessageType.USER else "Assistant"
            history_text += f"{role}: {msg.content}\n"
        
        prompt = f"""Previous conversation:
{history_text}

Knowledge base context:
{context}

Current user input: {user_input}

Please provide a helpful response based on the conversation history and available context."""
        
        return prompt
    
    async def cleanup(self):
        """Cleanup resources"""
        try:
            if self.client:
                await self.client.aclose()
                self.client = None
            logger.info("OpenRouter LLM service cleaned up successfully")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")