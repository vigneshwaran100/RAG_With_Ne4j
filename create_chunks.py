import os
import logging
from typing import List, Dict, Any
from docx import Document as DocxDocument
import fitz  # PyMuPDF
# from langchain.docstore.document import Document
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

class DocumentChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def detect_file_type(self, file_path: str) -> str:
        ext = os.path.splitext(file_path)[-1].lower()
        if ext == ".pdf":
            return "pdf"
        elif ext == ".docx":
            return "docx"
        else:
            return "text"
    
    def read_pdf(self, file_path: str) -> List[Document]:
        docs = []
        with fitz.open(file_path) as pdf:
            for i, page in enumerate(pdf):
                text = page.get_text("text").strip()
                if text:
                    docs.append(Document(
                        page_content=text, 
                        metadata={"page": i + 1, "source": os.path.basename(file_path)}
                    ))
        return docs
    
    def read_docx(self, file_path: str) -> List[Document]:
        doc = DocxDocument(file_path)
        text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        return [Document(
            page_content=text, 
            metadata={"source": os.path.basename(file_path)}
        )]
    
    def read_text(self, file_path: str) -> List[Document]:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        return [Document(
            page_content=text, 
            metadata={"source": os.path.basename(file_path)}
        )]
    
    def load_document(self, file_path: str) -> List[Document]:
        file_type = self.detect_file_type(file_path)
        if file_type == "pdf":
            return self.read_pdf(file_path)
        elif file_type == "docx":
            return self.read_docx(file_path)
        return self.read_text(file_path)
    
    def chunk_documents(self, documents: List[Document], doc_id: str) -> List[Dict[str, Any]]:
        """Convert documents to chunks with metadata for knowledge graph"""
        all_chunks = []
        
        for doc in documents:
            chunks = self.splitter.split_documents([doc])
            for i, chunk in enumerate(chunks):
                chunk_id = hashlib.sha1(
                    f"{doc_id}_{i}_{chunk.page_content[:100]}".encode()
                ).hexdigest()[:16]
                
                chunk_data = {
                    "chunk_id": f"chunk_{chunk_id}",
                    "text": chunk.page_content,
                    "order": i,
                    "page_number": doc.metadata.get("page", 1),
                    "source": doc.metadata.get("source", "unknown")
                }
                all_chunks.append(chunk_data)
        
        logger.info(f"Created {len(all_chunks)} chunks from document")
        return all_chunks
    
    def chunking(self, file_path: str, doc_id: str) -> List[Dict[str, Any]]:
        """Main method to process a file and return chunks"""
        documents = self.load_document(file_path)
        chunks = self.chunk_documents(documents, doc_id)
        print("Total Chunk Count: ",len(chunks))
        return chunks