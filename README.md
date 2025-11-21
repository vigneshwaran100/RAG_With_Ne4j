# RAG_With_Ne4j
The RAG system uses a vector index to store and retrieve chunk embeddings, enabling fast semantic search. Neo4j stores entities and relationships extracted from documents. Queries are matched via the vector index, related entities are expanded using Neo4j, and the LLM combines both sources for accurate contextual responses. This hybrid adds clarity
