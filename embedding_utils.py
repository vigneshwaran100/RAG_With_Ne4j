# embedding_utils.py
import os
import logging
from typing import List, Dict
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv('.env', override=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MPNetEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2"):
        """
        Initialize MPNet model for text embeddings using HuggingFaceEmbeddings
        """
        self.model_name = model_name
        self.embedder = HuggingFaceEmbeddings(model_name=model_name)
        self.embedding_dim = 768  # MPNet base has 768 dimensions
        
    def add_embeddings_to_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """
        Convert all chunks to embeddings and add to chunk data
        Returns chunks with embeddings added
        """
        try:
            # Extract text from chunks
            chunk_texts = [chunk["text"] for chunk in chunks]
            
            logger.info(f"Generating embeddings for {len(chunks)} chunks...")
            
            # Generate embeddings for all chunks at once
            embeddings = self.embedder.embed_documents(chunk_texts)
            
            # Add embeddings to each chunk
            for i, chunk in enumerate(chunks):
                chunk["embedding"] = embeddings[i]
            
            logger.info(f"Successfully added embeddings to {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

# Global instance
mpnet_embedder = MPNetEmbedder()
