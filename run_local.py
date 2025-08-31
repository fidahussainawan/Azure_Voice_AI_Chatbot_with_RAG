#!/usr/bin/env python3
"""
Local Development Runner for Voice ChatBot
Run this file to start the application locally
"""

import os
import sys
import logging
import subprocess
from pathlib import Path
import uvicorn
from dotenv import load_dotenv

# Add the app directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('voice_chatbot.log')
        ]
    )

def check_environment():
    """Check if all required environment variables are set"""
    load_dotenv()
    
    required_vars = [
        'AZURE_SPEECH_KEY',
        'AZURE_SPEECH_REGION', 
        'OPENROUTER_API_KEY'
    ]
    
    missing_vars = []
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        print("❌ Missing required environment variables:")
        for var in missing_vars:
            print(f"   - {var}")
        print("\n📝 Please copy .env.example to .env and fill in your API keys")
        return False
    
    print("✅ Environment variables configured")
    return True

def create_directories():
    """Create necessary directories"""
    directories = [
        'data',
        'data/documents',
        'data/chroma_db',
        'frontend/static/css',
        'frontend/static/js',
        'frontend/static/audio',
        'frontend/templates',
        'logs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✅ Directory structure created")

def install_dependencies():
    """Install Python dependencies"""
    try:
        print("📦 Installing dependencies...")
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], 
                      check=True, capture_output=True)
        print("✅ Dependencies installed")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False
    return True

def check_file_structure():
    """Check if all required files exist"""
    required_files = [
        'requirements.txt',
        'app/main.py',
        'app/config.py',
        'app/models.py',
        'frontend/templates/index.html',
        'frontend/static/css/style.css',
        'frontend/static/js/app.js'
    ]
    
    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    if missing_files:
        print("❌ Missing required files:")
        for file_path in missing_files:
            print(f"   - {file_path}")
        return False
    
    print("✅ File structure verified")
    return True

def create_sample_document():
    """Create a sample document for testing"""
    sample_content = """# Voice ChatBot Knowledge Base

## Overview
This is a sample document for testing the RAG (Retrieval-Augmented Generation) system.

## Features
- Voice-to-text conversion using Azure Speech Services
- Text generation using OpenRouter LLM providers
- Knowledge base search and retrieval
- Text-to-speech responses
- Real-time conversation interface

## Supported File Types
- PDF documents (.pdf)
- Microsoft Word documents (.docx) 
- Plain text files (.txt)
- Markdown files (.md)

## Getting Started
1. Upload your documents to the knowledge base
2. Start speaking or type your questions
3. The AI will search the knowledge base and provide informed responses
4. Listen to audio responses or read the text

## Tips for Best Results
- Speak clearly and at a normal pace
- Ask specific questions about your uploaded documents
- Use the text input for complex queries
- Upload relevant documents to improve response quality
"""
    
    sample_file = Path('data/documents/sample_docs.txt')
    if not sample_file.exists():
        sample_file.write_text(sample_content)
        print("✅ Sample document created")

def print_startup_info():
    """Print startup information"""
    print("\n" + "="*60)
    print("🎤 Voice ChatBot - Azure Speech + OpenRouter LLM + RAG")
    print("="*60)
    print("📋 Features:")
    print("   • Voice-to-text with Azure Speech Services")
    print("   • Multiple LLM providers via OpenRouter")  
    print("   • Local knowledge base with ChromaDB")
    print("   • Text-to-speech responses")
    print("   • Real-time web interface")
    print("\n🌐 Access the application at:")
    print("   http://localhost:8000")
    print("\n📚 API Documentation:")
    print("   http://localhost:8000/docs")
    print("\n🛑 Press Ctrl+C to stop the server")
    print("="*60 + "\n")

def main():
    """Main function to run the application"""
    print("🚀 Starting Voice ChatBot...")
    
    # Setup logging
    setup_logging()
    
    # Check environment
    if not check_environment():
        return 1
    
    # Create directories
    create_directories()
    
    # Check file structure
    if not check_file_structure():
        print("❌ Please ensure all required files are present")
        return 1
    
    # Install dependencies
    if not install_dependencies():
        return 1
    
    # Create sample document
    create_sample_document()
    
    # Print startup info
    print_startup_info()
    
    try:
        # Import and run the FastAPI app
        from app.main import app
        from app.config import settings
        
        uvicorn.run(
            app,
            host=settings.HOST,
            port=settings.PORT,
            reload=settings.DEBUG,
            log_level="info",
            access_log=True
        )
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Please check that all dependencies are installed correctly")
        return 1
    except KeyboardInterrupt:
        print("\n👋 Voice ChatBot stopped by user")
        return 0
    except Exception as e:
        logging.error(f"Failed to start application: {e}")
        print(f"❌ Failed to start application: {e}")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)