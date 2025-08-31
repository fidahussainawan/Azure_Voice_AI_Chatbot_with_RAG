"""
RAG (Retrieval-Augmented Generation) Service
Uses ChromaDB and LangChain for document storage and retrieval
"""

import os
import logging
import hashlib
import uuid
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
import asyncio

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader, PyPDFLoader
from langchain.schema import Document
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma

# ChromaDB
import chromadb
from chromadb.config import Settings

# Document processing
import PyPDF2
from docx import Document as DocxDocument

from ..config import RAG_CONFIG
from ..models import DocumentChunk, RAGResponse

logger = logging.getLogger(__name__)

class RAGService:
    """RAG system using ChromaDB and LangChain"""
    
    def __init__(self):
        self.chroma_client = None
        self.embeddings = None
        self.vectorstore = None
        self.text_splitter = None
        self.collection_name = "knowledge_base"
        self.db_path = RAG_CONFIG["chroma_db_path"]
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize RAG components"""
        try:
            # Create database directory
            os.makedirs(self.db_path, exist_ok=True)
            
            # Initialize embeddings
            self.embeddings = HuggingFaceEmbeddings(
                model_name=RAG_CONFIG["embedding_model"],
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            
            # Initialize text splitter
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=RAG_CONFIG["chunk_size"],
                chunk_overlap=RAG_CONFIG["chunk_overlap"],
                length_function=len,
                separators=["\n\n", "\n", " ", ""]
            )
            
            # Initialize ChromaDB
            self.chroma_client = chromadb.PersistentClient(
                path=self.db_path,
                settings=Settings(anonymized_telemetry=False)
            )
            
            # Initialize or get collection
            try:
                collection = self.chroma_client.get_collection(self.collection_name)
                logger.info(f"Using existing collection: {self.collection_name}")
            except Exception:
                collection = self.chroma_client.create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                logger.info(f"Created new collection: {self.collection_name}")
            
            # Initialize Chroma vectorstore
            self.vectorstore = Chroma(
                client=self.chroma_client,
                collection_name=self.collection_name,
                embedding_function=self.embeddings
            )
            
            logger.info("RAG service initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG service: {e}")
            raise
    
    def is_configured(self) -> bool:
        """Check if the service is properly configured"""
        return (self.chroma_client is not None and 
                self.embeddings is not None and 
                self.vectorstore is not None)
    
    async def add_document(
        self,
        filename: str,
        content: bytes,
        content_type: str
    ) -> str:
        """
        Add a document to the knowledge base
        
        Args:
            filename: Name of the document file
            content: Document content as bytes
            content_type: MIME type of the document
            
        Returns:
            Document ID
        """
        try:
            # Extract text from document based on type
            text_content = await self._extract_text(content, content_type, filename)
            
            if not text_content.strip():
                raise ValueError("No text content extracted from document")
            
            # Generate document ID
            doc_id = self._generate_doc_id(filename, content)
            
            # Split text into chunks
            chunks = self.text_splitter.split_text(text_content)
            
            # Process chunks
            documents = []
            for i, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": filename,
                        "document_id": doc_id,
                        "chunk_index": i,
                        "content_type": content_type,
                        "total_chunks": len(chunks)
                    }
                )
                documents.append(doc)
            
            # Add to vectorstore
            await asyncio.get_event_loop().run_in_executor(
                None, self.vectorstore.add_documents, documents
            )
            
            logger.info(f"Added document '{filename}' with {len(chunks)} chunks")
            return doc_id
            
        except Exception as e:
            logger.error(f"Error adding document '{filename}': {e}")
            raise
    
    async def _extract_text(self, content: bytes, content_type: str, filename: str) -> str:
        """Extract text from different document formats"""
        try:
            file_ext = Path(filename).suffix.lower()
            
            if file_ext == '.txt' or content_type.startswith('text/'):
                return content.decode('utf-8', errors='ignore')
            
            elif file_ext == '.pdf' or content_type == 'application/pdf':
                return await self._extract_pdf_text(content)
            
            elif file_ext == '.docx' or content_type == 'application/vnd.openxmlformats-officedocument.wordprocessingml.document':
                return await self._extract_docx_text(content)
            
            elif file_ext == '.md':
                return content.decode('utf-8', errors='ignore')
            
            else:
                # Try to decode as plain text
                return content.decode('utf-8', errors='ignore')
                
        except Exception as e:
            logger.error(f"Error extracting text from {filename}: {e}")
            raise
    
    async def _extract_pdf_text(self, content: bytes) -> str:
        """Extract text from PDF content"""
        try:
            import io
            pdf_file = io.BytesIO(content)
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Error extracting PDF text: {e}")
            raise
    
    async def _extract_docx_text(self, content: bytes) -> str:
        """Extract text from DOCX content"""
        try:
            import io
            docx_file = io.BytesIO(content)
            doc = DocxDocument(docx_file)
            
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Error extracting DOCX text: {e}")
            raise
    
    def _generate_doc_id(self, filename: str, content: bytes) -> str:
        """Generate unique document ID"""
        content_hash = hashlib.md5(content).hexdigest()[:8]
        return f"{Path(filename).stem}_{content_hash}"
    
    async def retrieve_relevant_chunks(
        self,
        query: str,
        max_chunks: int = 5,
        similarity_threshold: float = 0.7
    ) -> List[DocumentChunk]:
        """
        Retrieve relevant document chunks for a query
        
        Args:
            query: Search query
            max_chunks: Maximum number of chunks to return
            similarity_threshold: Minimum similarity score
            
        Returns:
            List of relevant document chunks
        """
        try:
            if not self.vectorstore:
                return []
            
            # Perform similarity search
            results = await asyncio.get_event_loop().run_in_executor(
                None,
                self.vectorstore.similarity_search_with_score,
                query,
                max_chunks
            )
            
            chunks = []
            for doc, score in results:
                if score >= similarity_threshold:
                    chunk = DocumentChunk(
                        id=f"{doc.metadata.get('document_id', 'unknown')}_{doc.metadata.get('chunk_index', 0)}",
                        content=doc.page_content,
                        source_document=doc.metadata.get('source', 'unknown'),
                        chunk_index=doc.metadata.get('chunk_index', 0),
                        metadata={**doc.metadata, 'similarity_score': score}
                    )
                    chunks.append(chunk)
            
            logger.info(f"Retrieved {len(chunks)} relevant chunks for query: {query[:50]}...")
            return chunks
            
        except Exception as e:
            logger.error(f"Error retrieving relevant chunks: {e}")
            return []
    
    async def generate_rag_response(
        self,
        query: str,
        max_chunks: int = 5,
        similarity_threshold: float = 0.7
    ) -> RAGResponse:
        """
        Generate RAG response with retrieved context
        
        Args:
            query: User query
            max_chunks: Maximum chunks to retrieve
            similarity_threshold: Minimum similarity score
            
        Returns:
            RAG response with context and sources
        """
        try:
            # Retrieve relevant chunks
            chunks = await self.retrieve_relevant_chunks(
                query, max_chunks, similarity_threshold
            )
            
            if not chunks:
                return RAGResponse(
                    answer="I don't have relevant information in my knowledge base to answer this question.",
                    sources=[],
                    relevance_scores=[],
                    query=query
                )
            
            # Build context from chunks
            context_parts = []
            relevance_scores = []
            
            for chunk in chunks:
                context_parts.append(f"Source: {chunk.source_document}\n{chunk.content}")
                relevance_scores.append(chunk.metadata.get('similarity_score', 0.0))
            
            context = "\n\n---\n\n".join(context_parts)
            
            return RAGResponse(
                answer=context,  # This will be processed by LLM service
                sources=chunks,
                relevance_scores=relevance_scores,
                query=query
            )
            
        except Exception as e:
            logger.error(f"Error generating RAG response: {e}")
            return RAGResponse(
                answer="I encountered an error while searching my knowledge base.",
                sources=[],
                relevance_scores=[],
                query=query
            )
    
    async def get_document_count(self) -> int:
        """Get total number of documents in the knowledge base"""
        try:
            collection = self.chroma_client.get_collection(self.collection_name)
            return collection.count()
        except Exception as e:
            logger.error(f"Error getting document count: {e}")
            return 0
    
    async def get_all_documents(self) -> List[Dict]:
        """Get list of all documents in the knowledge base"""
        try:
            collection = self.chroma_client.get_collection(self.collection_name)
            results = collection.get()
            
            # Group by document
            documents = {}
            for i, metadata in enumerate(results['metadatas']):
                doc_id = metadata.get('document_id', 'unknown')
                source = metadata.get('source', 'unknown')
                
                if doc_id not in documents:
                    documents[doc_id] = {
                        'document_id': doc_id,
                        'filename': source,
                        'chunk_count': 0,
                        'content_type': metadata.get('content_type', 'unknown')
                    }
                
                documents[doc_id]['chunk_count'] += 1
            
            return list(documents.values())
            
        except Exception as e:
            logger.error(f"Error getting all documents: {e}")
            return []
    
    async def delete_document(self, document_id: str) -> bool:
        """
        Delete a document from the knowledge base
        
        Args:
            document_id: ID of document to delete
            
        Returns:
            True if deleted successfully, False otherwise
        """
        try:
            collection = self.chroma_client.get_collection(self.collection_name)
            
            # Get all chunks for this document
            results = collection.get(
                where={"document_id": document_id}
            )
            
            if results['ids']:
                # Delete all chunks for this document
                collection.delete(ids=results['ids'])
                logger.info(f"Deleted document {document_id} with {len(results['ids'])} chunks")
                return True
            else:
                logger.warning(f"Document {document_id} not found")
                return False
                
        except Exception as e:
            logger.error(f"Error deleting document {document_id}: {e}")
            return False
    
    async def search_documents(self, query: str, limit: int = 10) -> List[Dict]:
        """
        Search documents by content
        
        Args:
            query: Search query
            limit: Maximum results to return
            
        Returns:
            List of matching documents with excerpts
        """
        try:
            results = await asyncio.get_event_loop().run_in_executor(
                None,
                self.vectorstore.similarity_search_with_score,
                query,
                limit
            )
            
            search_results = []
            for doc, score in results:
                result = {
                    'document_id': doc.metadata.get('document_id', 'unknown'),
                    'filename': doc.metadata.get('source', 'unknown'),
                    'content_type': doc.metadata.get('content_type', 'unknown'),
                    'excerpt': doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    'similarity_score': score,
                    'chunk_index': doc.metadata.get('chunk_index', 0)
                }
                search_results.append(result)
            
            return search_results
            
        except Exception as e:
            logger.error(f"Error searching documents: {e}")
            return []
    
    async def clear_knowledge_base(self) -> bool:
        """Clear all documents from the knowledge base"""
        try:
            # Delete and recreate collection
            self.chroma_client.delete_collection(self.collection_name)
            self.chroma_client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            
            # Reinitialize vectorstore
            self.vectorstore = Chroma(
                client=self.chroma_client,
                collection_name=self.collection_name,
                embedding_function=self.embeddings
            )
            
            logger.info("Knowledge base cleared successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing knowledge base: {e}")
            return False
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge base"""
        try:
            document_count = await self.get_document_count()
            all_docs = await self.get_all_documents()
            
            total_chunks = sum(doc['chunk_count'] for doc in all_docs)
            avg_chunks_per_doc = total_chunks / len(all_docs) if all_docs else 0
            
            content_types = {}
            for doc in all_docs:
                content_type = doc['content_type']
                content_types[content_type] = content_types.get(content_type, 0) + 1
            
            return {
                'total_documents': len(all_docs),
                'total_chunks': total_chunks,
                'average_chunks_per_document': round(avg_chunks_per_doc, 2),
                'content_types': content_types,
                'embedding_model': RAG_CONFIG["embedding_model"],
                'chunk_size': RAG_CONFIG["chunk_size"],
                'chunk_overlap': RAG_CONFIG["chunk_overlap"]
            }
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}
    
    async def cleanup(self):
        """Cleanup resources"""
        try:
            if self.chroma_client:
                # ChromaDB handles cleanup automatically
                self.chroma_client = None
            
            self.vectorstore = None
            self.embeddings = None
            
            logger.info("RAG service cleaned up successfully")
            
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")