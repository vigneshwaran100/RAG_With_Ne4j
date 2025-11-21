import logging
from neo4j import GraphDatabase
import numpy as np
import openai
from embedding_utils import mpnet_embedder
from dotenv import load_dotenv
import os
from collections import Counter
import re
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
load_dotenv('.env', override=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Neo4jMultiRetriever")

openai.api_key = os.getenv("OPENAI_API_KEY")

class Neo4jVectorRetriever:
    def __init__(self):
        self.uri = os.getenv("NEO4J_URI")
        self.user = os.getenv("NEO4J_USERNAME")
        self.password = os.getenv("NEO4J_PASSWORD")
        self.database = os.getenv("NEO4J_DATABASE")
        self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password), database=self.database)
        logger.info("Connected to Neo4j database successfully.")

    def close(self):
        self.driver.close()

    def vector_search(self, query_text: str, top_k: int = 5, score_threshold: float = 0.3):
        """Pure vector similarity search on embeddings."""
        try:
            query_embedding = mpnet_embedder.embedder.embed_query(query_text)
            query_embedding = np.array(query_embedding).tolist()
            cypher = """
            CALL db.index.vector.queryNodes('chunk_embeddings', $top_k, $query_embedding)
            YIELD node, score
            WHERE score > $score_threshold
            RETURN node.chunk_id AS chunk_id, node.text AS text, score
            ORDER BY score DESC
            """
            with self.driver.session() as session:
                results = session.run(cypher, {"query_embedding": query_embedding, "top_k": top_k, "score_threshold": score_threshold})
                return [{
                    "chunk_id": record["chunk_id"],
                    "text": record["text"],
                    "score": round(record["score"], 4)
                } for record in results]
        except Exception as e:
            logger.error(f"Vector search error: {e}")
            return []

    def relational_search(self, query_text: str, top_k: int = 5, score_threshold: float = 0.5):
        """Vector search plus filtering to nodes connected via MENTIONS/RELATES_TO relationships."""
        try:
            query_embedding = mpnet_embedder.embedder.embed_query(query_text)
            query_embedding = np.array(query_embedding).tolist()
            cypher ="""
            CALL db.index.vector.queryNodes('chunk_embeddings', $top_k, $query_embedding)
            YIELD node, score
            WHERE score > $score_threshold
            OPTIONAL MATCH (node)-[:MENTIONS]->(e:Entity)
            OPTIONAL MATCH (e)-[:RELATES_TO]->(t:Entity)
            WITH node, score, collect(DISTINCT e.name) AS mentioned_entities, collect(DISTINCT t.name) AS related_targets
            WHERE size(mentioned_entities) > 0 OR size(related_targets) > 0
            RETURN node.chunk_id AS chunk_id, node.text AS text, score, mentioned_entities, related_targets
            ORDER BY score DESC
            """
            with self.driver.session() as session:
                results = session.run(
                    cypher,
                    {"query_embedding": query_embedding, "top_k": top_k, "score_threshold": score_threshold}
                )
                return [{
                    "chunk_id": r["chunk_id"],
                    "text": r["text"],
                    "score": round(r["score"], 4),
                    "mentioned_entities": r["mentioned_entities"],
                    "related_targets": r["related_targets"]
                } for r in results]

        except Exception as e:
            logger.error(f"Relational search error: {e}")
            return []
        
    def semantic_with_context(self, query_text: str, top_k: int = 3):
        """
        Retrieve top-k semantically similar chunks along with their immediate
        neighbors based on sequential IDs (head and tail).
        """
        try:
            # Step 1: Embed the query
            query_embedding = mpnet_embedder.embedder.embed_query(query_text)
            query_embedding = np.array(query_embedding).tolist()

            with self.driver.session() as session:
                # Step 2: Get top-k semantically similar chunks
                vector_cypher = """
                CALL db.index.vector.queryNodes('chunk_embeddings', $top_k, $query_embedding)
                YIELD node, score
                RETURN node.chunk_id AS chunk_id, node.text AS text, id(node) AS node_id, score
                ORDER BY score DESC
                """
                vector_results = session.run(vector_cypher, {
                    "query_embedding": query_embedding,
                    "top_k": top_k
                })

                top_chunks = [{
                    "chunk_id": r["chunk_id"],
                    "text": r["text"],
                    "node_id": r["node_id"],
                    "score": round(r["score"], 4)
                } for r in vector_results]

                if not top_chunks:
                    return []

                # Step 3: Retrieve head and tail chunks based on sequential id
                context_chunks = []
                context_cypher = """
                MATCH (c:Chunk)
                WHERE id(c) = $head_id OR id(c) = $tail_id
                RETURN c.chunk_id AS chunk_id, c.text AS text, id(c) AS node_id
                """

                for chunk in top_chunks:
                    head_id = chunk["node_id"] - 1
                    tail_id = chunk["node_id"] + 1

                    context_results = session.run(context_cypher, {
                        "head_id": head_id,
                        "tail_id": tail_id
                    })

                    for r in context_results:
                        context_chunks.append({
                            "chunk_id": r["chunk_id"],
                            "text": r["text"],
                            "node_id": r["node_id"]
                        })

                # Step 4: Combine top chunks + context chunks
                combined_chunks = top_chunks + context_chunks

                # Step 5: Deduplicate and sort by node_id
                seen = set()
                combined_unique = []
                for c in sorted(combined_chunks, key=lambda x: x["chunk_id"]):
                    if c["chunk_id"] not in seen:
                        combined_unique.append(c)
                        seen.add(c["chunk_id"])

                return combined_unique

        except Exception as e:
            logger.error(f"Error in semantic_with_context: {e}")
            return []

    
#     def semantic_relational_search(self, query_text: str, top_k: int = 5, score_threshold: float = 0.3):
#         """
#         Hybrid retrieval:
#         1. Retrieve top semantically similar chunks with embeddings.
#         2. Retrieve relational chunks connected via shared entities (max 5 entities per chunk).
#         3. Combine all chunks.
#         4. Sort all combined chunks by chunk 'order' ascending.
#         5. Return only the first top_k chunks from sorted list.
#         """
#         try:
#             query_embedding = mpnet_embedder.embedder.embed_query(query_text)
#             query_embedding = np.array(query_embedding).tolist()

#             with self.driver.session() as session:
#                 # Vector search for semantic relevant chunks (get order also)
#                 vector_cypher = """
#                 CALL db.index.vector.queryNodes('chunk_embeddings', $top_k, $query_embedding)
#                 YIELD node, score
#                 WHERE score > $score_threshold
#                 RETURN node.chunk_id AS chunk_id, node.text AS text, node.order AS order, score
#                 ORDER BY score DESC
#                 """
#                 vector_results = session.run(vector_cypher, {
#                     "query_embedding": query_embedding,
#                     "top_k": top_k,
#                     "score_threshold": score_threshold
#                 })
#                 top_chunks = [{
#                     "chunk_id": r["chunk_id"],
#                     "text": r["text"],
#                     "order": r["order"],
#                     "score": round(r["score"], 4)
#                 } for r in vector_results]

#                 if not top_chunks:
#                     return []

#                 top_chunk_ids = [c["chunk_id"] for c in top_chunks]

#                 # Relational search: connected chunks via shared entities, max 5 entities per chunk
#                 relational_cypher = """
#                         MATCH (c:Chunk)-[:MENTIONS]->(:Entity)<-[:MENTIONS]-(related:Chunk)
# WHERE c.chunk_id IN $top_chunk_ids 
#   AND NOT related.chunk_id IN $top_chunk_ids
# WITH related, COUNT([ (related)-[:MENTIONS]->(e:Entity) | e ]) AS entity_count
# WHERE entity_count <= 5
# RETURN DISTINCT related.chunk_id AS chunk_id, related.text AS text, related.order AS order
# """

#                 relational_results = session.run(relational_cypher, {"top_chunk_ids": top_chunk_ids})

#                 related_chunks = [{
#                     "chunk_id": r["chunk_id"],
#                     "text": r["text"],
#                     "order": r["order"]
#                 } for r in relational_results]

#             # Combine all retrieved chunks
#             combined_chunks = top_chunks + related_chunks

#             # Sort combined chunks by 'order' ascending and return top_k
#             combined_chunks_sorted = sorted(combined_chunks, key=lambda x: x.get("order", float('inf')))
#             return combined_chunks

#         except Exception as e:
#             logger.error(f"Error in semantic_relational_search: {e}")
#             return []



    

    # def hybrid_search(self, query_text: str, keyword: str = "", top_k: int = 5, score_threshold: float = 0.3):
    #     """Hybrid search combining vector similarity and keyword filtering."""
    #     try:
    #         query_embedding = mpnet_embedder.embedder.embed_query(query_text)
    #         query_embedding = np.array(query_embedding).tolist()
    #         cypher = """
    #         CALL db.index.vector.queryNodes('chunk_embeddings', $top_k, $query_embedding)
    #         YIELD node, score
    #         WHERE score > $score_threshold AND node.text CONTAINS $keyword
    #         RETURN node.chunk_id AS chunk_id, node.text AS text, score
    #         ORDER BY score DESC
    #         """
    #         with self.driver.session() as session:
    #             results = session.run(cypher, {
    #                 "query_embedding": query_embedding,
    #                 "top_k": top_k,
    #                 "score_threshold": score_threshold,
    #                 "keyword": keyword
    #             })
    #             return [{
    #                 "chunk_id": record["chunk_id"],
    #                 "text": record["text"],
    #                 "score": round(record["score"], 4)
    #             } for record in results]
    #     except Exception as e:
    #         logger.error(f"Hybrid search error: {e}")
    #         return []
    def hybrid_search(self, query_text: str, keyword: str = "", top_k: int = 5, score_threshold: float = 0.3):
        """Hybrid search combining vector similarity and automatic keyword extraction."""
        try:
            # --- Step 1: Auto keyword extraction if not provided ---
            keyword = self.extract_keyword(query_text)
            logger.info(f"Auto-extracted keyword: {keyword}")

            # --- Step 2: Generate query embedding ---
            query_embedding = mpnet_embedder.embedder.embed_query(query_text)
            query_embedding = np.array(query_embedding).tolist()

            # --- Step 3: Hybrid vector + keyword search ---
            cypher = """
            CALL db.index.vector.queryNodes('chunk_embeddings', $top_k, $query_embedding)
            YIELD node, score
            WHERE score > $score_threshold AND node.text CONTAINS $keyword
            RETURN node.chunk_id AS chunk_id, node.text AS text, score
            ORDER BY score DESC
            """
            with self.driver.session() as session:
                results = session.run(cypher, {
                    "query_embedding": query_embedding,
                    "top_k": top_k,
                    "score_threshold": score_threshold,
                    "keyword": keyword
                })
                return [{
                    "chunk_id": record["chunk_id"],
                    "text": record["text"],
                    "score": round(record["score"], 4)
                } for record in results]

        except Exception as e:
            logger.error(f"Hybrid search error: {e}")
            return []

    def extract_keyword(self, text: str) -> str:
        """Lightweight keyword extraction from query text."""
        stop_words = set(stopwords.words("english"))
        words = re.findall(r"\b\w+\b", text.lower())
        words = [w for w in words if w not in stop_words and len(w) > 2]
        if not words:
            return ""
        common = Counter(words).most_common(1)[0][0]
        print(common)
        return common


if __name__ == "__main__":
    retriever = Neo4jVectorRetriever()
    while True:
        try:
            # user_query = input("Enter query for vector search: ")
            # vector_results = retriever.vector_search(user_query)
            # # logger.info(f"Vector Search Results: {vector_results}")
            # for i in vector_results:
            #     print(i["text"])    
            #     print("\n\n") 
               
            # user_query = input("Enter query for relational search: ")
            # relational_results = retriever.semantic_with_context(user_query)
            # # logger.info(f"Sequential Search Results: {relational_results}")
            # for i in relational_results:
            #     print('*'*40)
            #     print(i["text"])  
            #     # print(i["mentioned_entities"])
            #     # print(i["related_targets"])  
            #     print('*'*40)
            #     print("\n\n")

            user_query = input("Enter query for relational search: ")
            relational_results = retriever.relational_search(user_query)
            # logger.info(f"Relational Search Results: {relational_results}")
            for i in relational_results:
                print('-_-'*40)
                print(i["text"])  
                print(i["mentioned_entities"])
                print(i["related_targets"])  
                print('*'*40)
                print("\n\n")

            # user_query = input("Enter query for hybrid search: ")
            # keyword = input("Enter keyword filter for hybrid search (optional): ").strip()
            # hybrid_results = retriever.hybrid_search(user_query, keyword=keyword)
            # # logger.info(f"Hybrid Search Results: {hybrid_results}")
            # for i in hybrid_results:
            #     print(i["text"])    
            #     print("\n\n")

        finally:
            retriever.close()
#===========================================================================================
