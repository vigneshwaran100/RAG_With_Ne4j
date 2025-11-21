# main.py - FIXED VERSION
import os
import logging
import hashlib
from typing import List, Dict, Any
from create_chunks import DocumentChunker
from NER_extraction import EntityRelationshipExtractor
from neo4j_ingestion import Neo4jKnowledgeGraphBuilder
from llm_api_response import success_response, error_response
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv('.env', override=True)

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class KnowledgeGraphOrchestrator:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 50, model_name: str = "gpt-4"):
        self.chunker = DocumentChunker(chunk_size, chunk_overlap)
        self.extractor = EntityRelationshipExtractor(model_name=model_name)
        self.graph_builder = Neo4jKnowledgeGraphBuilder()
    
    def process_file(self, file_path: str) -> Dict[str, Any]:
        """Main method to process a file and build knowledge graph"""
        if not os.path.exists(file_path):
            return error_response(
                error="File not found",
                message=f"File not found: {file_path}",
                metadata={"file_name": os.path.basename(file_path)}
            )
        
        # Check if OpenAI API key is available
        if not os.getenv("OPENAI_API_KEY"):
            return error_response(
                error="OpenAI API key not configured",
                message="OPENAI_API_KEY environment variable not set",
                metadata={"file_name": os.path.basename(file_path)}
            )
        
        try:
            # Step 1: Chunk the document
            doc_id = f"doc_{hashlib.sha256(file_path.encode()).hexdigest()[:16]}"
            logger.info(f"Step 1: Chunking document {file_path}")
            chunks = self.chunker.chunking(file_path, doc_id)
            
            if not chunks:
                return error_response(
                    error="No content extracted",
                    message="No chunks created from document",
                    metadata={"file_name": os.path.basename(file_path)}
                )
            
            # Step 2: Extract entities and relationships from each chunk
            logger.info(f"Step 2: Extracting entities and relationships from {len(chunks)} chunks")
            extraction_results = []
            successful_chunks = 0
            
            for i, chunk in enumerate(chunks):
                logger.info(f"Processing chunk {i+1}/{len(chunks)}")
                try:
                    result = self.extractor.process_chunk(chunk)
                    extraction_results.append(result)
                    
                    if result["entities"]:
                        successful_chunks += 1
                        logger.info(f"  - Found {len(result['entities'])} entities and {len(result['relationships'])} relationships")
                    else:
                        logger.info(f"  - No entities found in this chunk")
                        
                except Exception as e:
                    logger.error(f"Error processing chunk {i+1}: {e}")
                    continue
            
            if not extraction_results:
                return error_response(
                    error="No entities extracted",
                    message="No entities could be extracted from any chunks",
                    metadata={"file_name": os.path.basename(file_path)}
                )
            
            # Step 3: Build knowledge graph
            logger.info("Step 3: Building knowledge graph in Neo4j")
            success = self.graph_builder.build_knowledge_graph(file_path, extraction_results)
            
            if success:
                total_entities = sum(len(r["entities"]) for r in extraction_results)
                total_relationships = sum(len(r["relationships"]) for r in extraction_results)
                
                return success_response(
                    data={
                        "chunks_processed": len(chunks),
                        "entities_extracted": total_entities,
                        "relationships_extracted": total_relationships
                    },
                    message="Knowledge graph built successfully",
                    metadata={
                        "doc_id": doc_id,
                        "file_name": os.path.basename(file_path),
                        "file_path": file_path,
                        "successful_chunks": successful_chunks
                    }
                )
            else:
                return error_response(
                    error="Knowledge graph creation failed",
                    message="Failed to build knowledge graph in Neo4j",
                    metadata={"file_name": os.path.basename(file_path)}
                )
                
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {e}")
            return error_response(
                error="Processing failed",
                message=str(e),
                metadata={"file_name": os.path.basename(file_path)}
            )
    
    # def batch_process_files(self, file_paths: List[str]) -> Dict[str, Any]:
    #     """Process multiple files"""
    #     results = []
    #     successful_files = 0
    #     failed_files = 0
        
    #     for file_path in file_paths:
    #         logger.info(f"Processing file: {file_path}")
    #         result = self.process_file(file_path)
    #         results.append(result)
            
    #         if result.get("status") == "success":
    #             successful_files += 1
    #         else:
    #             failed_files += 1
        
    #     return success_response(
    #         data={
    #             "total_files": len(file_paths),
    #             "successful_files": successful_files,
    #             "failed_files": failed_files,
    #             "results": results
    #         },
    #         message=f"Batch processing completed: {successful_files} successful, {failed_files} failed",
    #         metadata={
    #             "success_count": successful_files,
    #             "failed_count": failed_files
    #         }
    #     )
    
    def close(self):
        """Clean up resources"""
        self.graph_builder.close()

def main():
    # Check environment variables
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY environment variable not set")
        print("Please set it with: export OPENAI_API_KEY='your-api-key'")
        return
    
    if not os.getenv("NEO4J_URI"):
        print("WARNING: NEO4J_URI not set, using default: bolt://localhost:7687")
    
    # Initialize orchestrator
    orchestrator = KnowledgeGraphOrchestrator(
        chunk_size=500,
        chunk_overlap=100,
        model_name="gpt-4"
    )
    
    try:
        # Process a single file
        file_path = "JK.docx"  

        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            print("Please create a sample file or update the file_path variable")
            return
            
        print(f"Processing file: {file_path}")
        result = orchestrator.process_file(file_path)
        
        # Print result
        print("\n" + "="*50)
        print("PROCESSING RESULT:")
        print("="*50)
        print(f"Status: {result['status']}")
        if result['status'] == 'success':
            data = result['data']
            metadata = result.get('metadata', {})
            print(f"Chunks processed: {data['chunks_processed']}")
            print(f"Entities extracted: {data['entities_extracted']}")
            print(f"Relationships extracted: {data['relationships_extracted']}")
            print(f"Document ID: {metadata.get('doc_id', 'N/A')}")
            print(f"Successful chunks: {metadata.get('successful_chunks', 0)}")
        else:
            print(f"Error: {result['error']}")
            print(f"Message: {result['message']}")
        
    except Exception as e:
        print(f"Unexpected error: {e}")
    finally:
        # Clean up
        orchestrator.close()

if __name__ == "__main__":
    main()