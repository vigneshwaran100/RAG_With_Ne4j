# neo4j_ingestion.py - FIXED VERSION
import os
import logging
from typing import List, Dict, Any
from neo4j import GraphDatabase
from datetime import datetime
from embedding_utils import mpnet_embedder

from dotenv import load_dotenv

# Load environment variables
load_dotenv('.env', override=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Neo4jKnowledgeGraphBuilder:
    def __init__(self):
        self.uri = os.getenv("NEO4J_URI")
        self.user = os.getenv("NEO4J_USERNAME")
        self.password = os.getenv("NEO4J_PASSWORD")
        self.database = os.getenv("NEO4J_DATABASE")
        self.embedding_dim = mpnet_embedder.embedding_dim
        self.driver = GraphDatabase.driver(
            self.uri, 
            auth=(self.user, self.password),
            database=self.database
        )
    
    def close(self):
        self.driver.close()
    
    def ensure_constraints(self):
        """Create necessary constraints for the knowledge graph"""
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (r:Relationship) REQUIRE r.rel_id IS UNIQUE"
        ]
        
        with self.driver.session() as session:
            for constraint in constraints:
                session.run(constraint)
        logger.info("Database constraints ensured")
    
    def create_document_node(self, file_path: str, doc_id: str):
        """Create a Document node for the source file"""
        file_name = os.path.basename(file_path)
        file_size = os.path.getsize(file_path)
        
        with self.driver.session() as session:
            session.run(
                """
                MERGE (d:Document {doc_id: $doc_id})
                SET d.file_name = $file_name,
                    d.file_path = $file_path,
                    d.file_size = $file_size,
                    d.ingestion_date = datetime()
                """,
                {
                    "doc_id": doc_id,
                    "file_name": file_name,
                    "file_path": file_path,
                    "file_size": file_size
                }
            )
    
    def create_chunk_nodes(self, chunks: List[Dict], doc_id: str):
        """Create chunk nodes and link to document"""
        for chunk in chunks:
            with self.driver.session() as session:
                # Create chunk node
                session.run(
                    """
                    MERGE (c:Chunk {chunk_id: $chunk_id})
                    SET c.text = $text,
                        c.order = $order,
                        c.page_number = $page_number,
                        c.source = $source,
                        c.created_at = datetime()
                    """,
                    {
                        "chunk_id": chunk["chunk_id"],
                        "text": chunk["text"],
                        "order": chunk["order"],
                        "page_number": chunk.get("page_number", 1),
                        "source": chunk["source"]
                    }
                )
                
                # Link chunk to document
                session.run(
                    """
                    MATCH (d:Document {doc_id: $doc_id}), (c:Chunk {chunk_id: $chunk_id})
                    MERGE (d)-[r:HAS_CHUNK]->(c)
                    SET r.order = $order
                    """,
                    {"doc_id": doc_id, "chunk_id": chunk["chunk_id"], "order": chunk["order"]}
                )
    
    def create_entity_nodes(self, entities: List[Dict]):
        """Create entity nodes from extracted entities"""
        for entity in entities:
            with self.driver.session() as session:
                session.run(
                    """
                    MERGE (e:Entity {entity_id: $entity_id})
                    SET e.name = $name,
                        e.type = $type,
                        e.description = $description,
                        e.created_at = datetime()
                    """,
                    {
                        "entity_id": entity["entity_id"],
                        "name": entity["name"],
                        "type": entity["type"],
                        "description": entity.get("description", "")
                    }
                )
    
    def create_relationships(self, relationships: List[Dict]):
        """Create relationships between entities"""
        for rel in relationships:
            with self.driver.session() as session:
                session.run(
                    """
                    MATCH (source:Entity {entity_id: $source_id})
                    MATCH (target:Entity {entity_id: $target_id})
                    MERGE (source)-[r:RELATES_TO {rel_id: $rel_id}]->(target)
                    SET r.type = $type,
                        r.description = $description,
                        r.source = $source
                    """,
                    {
                        "source_id": rel["source_id"],
                        "target_id": rel["target_id"],
                        "rel_id": rel["rel_id"],
                        "type": rel["type"],
                        "description": rel.get("description", ""),
                        "source": "llm_extraction"
                    }
                )
    
    def link_entities_to_chunks(self, chunk_entities: List[Dict]):
        """Link entities to the chunks where they appear"""
        for ce in chunk_entities:
            with self.driver.session() as session:
                session.run(
                    """
                    MATCH (c:Chunk {chunk_id: $chunk_id})
                    MATCH (e:Entity {entity_id: $entity_id})
                    MERGE (c)-[r:MENTIONS]->(e)
                    SET r.created_at = datetime()
                    """,
                    {
                        "chunk_id": ce["chunk_id"],
                        "entity_id": ce["entity_id"]
                    }
                )

    def create_vector_index(self):
        """Create vector index for chunk embeddings"""
        try:
            with self.driver.session() as session:
                session.run("""
                CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS
                FOR (c:Chunk) ON (c.embedding)
                OPTIONS {
                    indexConfig: {
                        `vector.dimensions`: $dimension,
                        `vector.similarity_function`: 'cosine'
                    }
                }
                """, {"dimension": self.embedding_dim})
                logger.info("Vector index created successfully")
        except Exception as e:
            logger.error(f"Error creating vector index: {e}")
    
    def add_embeddings_to_neo4j(self, chunks_with_embeddings: List[Dict]):
        """Add embeddings to chunk nodes in Neo4j"""
        try:
            for chunk in chunks_with_embeddings:
                with self.driver.session() as session:
                    session.run("""
                    MATCH (c:Chunk {chunk_id: $chunk_id})
                    SET c.embedding = $embedding
                    """, {
                        "chunk_id": chunk["chunk_id"],
                        "embedding": chunk["embedding"]
                    })
            logger.info(f"Updated {len(chunks_with_embeddings)} chunks with embeddings")
        except Exception as e:
            logger.error(f"Error adding embeddings to Neo4j: {e}")
            raise
    
    # def build_knowledge_graph(self, file_path: str, extraction_results: List[Dict]):
    #     """Build complete knowledge graph from extraction results"""
    #     try:
    #         import hashlib
    #         doc_id = f"doc_{hashlib.sha256(file_path.encode()).hexdigest()[:16]}"
            
    #         # Ensure constraints
    #         self.ensure_constraints()
            
    #         # Create document node
    #         self.create_document_node(file_path, doc_id)
            
    #         # Collect all chunks, entities, relationships
    #         all_chunks = []
    #         all_entities = []
    #         all_relationships = []
    #         all_chunk_entities = []
            
    #         for result in extraction_results:
    #             all_chunks.append(result["chunk"])
    #             all_entities.extend(result["entities"])
    #             all_relationships.extend(result["relationships"])
    #             all_chunk_entities.extend(result["chunk_entities"])
            
    #         # Remove duplicate entities
    #         unique_entities = {e["entity_id"]: e for e in all_entities}.values()
    #         unique_relationships = {r["rel_id"]: r for r in all_relationships}.values()
            
    #         # Create nodes and relationships
    #         self.create_chunk_nodes(all_chunks, doc_id)
    #         self.create_entity_nodes(unique_entities)
    #         self.create_relationships(unique_relationships)
    #         self.link_entities_to_chunks(all_chunk_entities)
            
    #         logger.info(f"Knowledge graph built successfully for {file_path}")
    #         return True
            
    #     except Exception as e:
    #         logger.error(f"Error building knowledge graph: {e}")
    #         return False
    def build_knowledge_graph(self, file_path: str, extraction_results: List[Dict]):
        """Build complete knowledge graph from extraction results"""
        try:
            import hashlib
            doc_id = f"doc_{hashlib.sha256(file_path.encode()).hexdigest()[:16]}"
            
            # Ensure constraints
            self.ensure_constraints()
            
            # Create vector index
            self.create_vector_index()
            
            # Create document node
            self.create_document_node(file_path, doc_id)
            
            # Collect all chunks, entities, relationships
            all_chunks = []
            all_entities = []
            all_relationships = []
            all_chunk_entities = []
            
            for result in extraction_results:
                all_chunks.append(result["chunk"])
                all_entities.extend(result["entities"])
                all_relationships.extend(result["relationships"])
                all_chunk_entities.extend(result["chunk_entities"])
            
            # Remove duplicate entities
            unique_entities = {e["entity_id"]: e for e in all_entities}.values()
            unique_relationships = {r["rel_id"]: r for r in all_relationships}.values()
            
            # Create nodes and relationships
            self.create_chunk_nodes(all_chunks, doc_id)
            
            # ADD EMBEDDINGS TO CHUNKS
            chunks_with_embeddings = mpnet_embedder.add_embeddings_to_chunks(all_chunks)
            self.add_embeddings_to_neo4j(chunks_with_embeddings)
            
            self.create_entity_nodes(unique_entities)
            self.create_relationships(unique_relationships)
            self.link_entities_to_chunks(all_chunk_entities)
            
            logger.info(f"Knowledge graph built successfully for {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error building knowledge graph: {e}")
            return False