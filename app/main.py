"""
Voice ChatBot Main Application
FastAPI-based voice chatbot with Azure Speech Services and OpenRouter LLM
"""

import os
import logging
from pathlib import Path
from typing import List, Optional
import asyncio

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from .config import settings
from .models import ChatMessage, ConversationResponse, UploadResponse
from .services.conversation_service import ConversationService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Voice ChatBot",
    description="Azure Speech + OpenRouter LLM + RAG Voice Assistant",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files and templates
app.mount("/static", StaticFiles(directory="frontend/static"), name="static")
templates = Jinja2Templates(directory="frontend/templates")

# Initialize conversation service
conversation_service = ConversationService()

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    try:
        await conversation_service.initialize()
        logger.info("Voice ChatBot application started successfully")
    except Exception as e:
        logger.error(f"Failed to initialize application: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    await conversation_service.cleanup()
    logger.info("Voice ChatBot application shutdown complete")

@app.get("/", response_class=HTMLResponse)
async def get_chat_interface(request: Request):
    """Serve the main chat interface"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/upload-audio", response_model=ConversationResponse)
async def process_voice_input(audio_file: UploadFile = File(...)):
    """
    Process voice input through the complete pipeline:
    1. Speech-to-Text (Azure)
    2. RAG + LLM Processing (OpenRouter)
    3. Text-to-Speech (Azure)
    """
    try:
        if not audio_file.content_type.startswith('audio/'):
            raise HTTPException(status_code=400, detail="File must be audio format")
        
        # Read audio file
        audio_data = await audio_file.read()
        
        # Process through conversation service
        response = await conversation_service.process_voice_input(audio_data)
        
        return response
        
    except Exception as e:
        logger.error(f"Error processing voice input: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/synthesize-speech")
async def get_speech_audio(text: str, voice: Optional[str] = "en-US-AriaNeural"):
    """Generate speech audio from text"""
    try:
        audio_data = await conversation_service.synthesize_speech(text, voice)
        
        def audio_stream():
            yield audio_data
        
        return StreamingResponse(
            audio_stream(),
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=response.wav"}
        )
        
    except Exception as e:
        logger.error(f"Error synthesizing speech: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/upload-documents", response_model=UploadResponse)
async def upload_knowledge_documents(files: List[UploadFile] = File(...)):
    """Upload documents to the knowledge base"""
    try:
        processed_files = []
        
        for file in files:
            # Validate file type
            allowed_extensions = ['.txt', '.pdf', '.docx', '.md']
            file_ext = Path(file.filename).suffix.lower()
            
            if file_ext not in allowed_extensions:
                continue
                
            # Read file content
            content = await file.read()
            
            # Process document
            doc_id = await conversation_service.add_document(
                filename=file.filename,
                content=content,
                content_type=file.content_type
            )
            
            processed_files.append({
                "filename": file.filename,
                "document_id": doc_id,
                "size": len(content)
            })
        
        return UploadResponse(
            success=True,
            message=f"Successfully processed {len(processed_files)} documents",
            files=processed_files
        )
        
    except Exception as e:
        logger.error(f"Error uploading documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/conversation-history", response_model=List[ChatMessage])
async def get_conversation_history():
    """Get the current conversation history"""
    try:
        return conversation_service.get_conversation_history()
    except Exception as e:
        logger.error(f"Error getting conversation history: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/clear-history")
async def clear_conversation_history():
    """Clear the conversation history"""
    try:
        conversation_service.clear_conversation_history()
        return {"success": True, "message": "Conversation history cleared"}
    except Exception as e:
        logger.error(f"Error clearing conversation history: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "services": {
            "speech": conversation_service.speech_service.is_configured(),
            "llm": conversation_service.llm_service.is_configured(),
            "rag": conversation_service.rag_service.is_configured()
        }
    }

@app.post("/api/text-chat", response_model=ConversationResponse)
async def process_text_input(message: ChatMessage):
    """Process text-only input (for testing without voice)"""
    try:
        response = await conversation_service.process_text_input(message.content)
        return response
    except Exception as e:
        logger.error(f"Error processing text input: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request: Request, exc):
    return templates.TemplateResponse("index.html", {"request": request}, status_code=404)

@app.exception_handler(500)
async def internal_error_handler(request: Request, exc):
    logger.error(f"Internal server error: {exc}")
    return {"error": "Internal server error", "detail": str(exc)}

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info"
    )