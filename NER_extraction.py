# import os
# import logging
# import hashlib
# import json
# from typing import List, Dict, Any
# # from langchain_core.chains import LLMChain
# from langchain.chains import LLMChain
# from langchain_core.prompts import PromptTemplate

# # from langchain.prompts import PromptTemplate
# from langchain_openai import ChatOpenAI
# from dotenv import load_dotenv

# # Load environment variables
# load_dotenv('.env', override=True)

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# class EntityRelationshipExtractor:
#     def __init__(self, model_name: str = "gpt-4", temperature: float = 0.5):
#         # Using OpenAI
#         self.llm = ChatOpenAI(
#             model=model_name, 
#             temperature=temperature,
#             openai_api_key=os.getenv("OPENAI_API_KEY")
#         )
        
#         # Entity extraction prompt
#         self.entity_prompt = PromptTemplate(
#             input_variables=["text"],
#             template="""Analyze the following text and extract all important entities. 
#             For each entity, provide:
#             - name: The exact name of the entity
#             - description: Brief description or context
#             - type: Type of entities based on text alone.

#             Text: {text}

#             Return ONLY a JSON array format without any additional text:
#             [
#               {{"name": "entity_name", "type": "ENTITY_TYPE", "description": "entity_description"}}
#             ]

#             Entities:"""
#         )
        
#         # Relationship extraction prompt
#         self.relationship_prompt = PromptTemplate(
#             input_variables=["text", "entities"],
#             template="""Analyze the following text and identify relationships between the entities.

#             Text: {text}
            
#             Available entities: {entities}

#             For each relationship, provide:
#             - source: The source entity name
#             - target: The target entity name  
#             - type: Type of relationship based on the text and entities

#             - description: Brief description of the relationship

#             Return ONLY a JSON array format without any additional text:
#             [
#               {{"source": "source_entity", "target": "target_entity", "type": "RELATIONSHIP_TYPE", "description": "relationship_desc"}}
#             ]

#             Relationships:"""
#         )
        
#         self.entity_chain = LLMChain(llm=self.llm, prompt=self.entity_prompt)
#         self.relationship_chain = LLMChain(llm=self.llm, prompt=self.relationship_prompt)
    
#     def extract_entities(self, text: str) -> List[Dict[str, Any]]:
#         """Extract entities from text using OpenAI"""
#         try:
#             if len(text.strip()) < 10:  # Skip very short texts
#                 return []
                
#             response = self.entity_chain.run(text=text)
#             logger.debug(f"Entity extraction response: {response}")
            
#             # Clean the response and parse JSON
#             response = response.strip()
            
#             # Remove markdown code blocks if present
#             if response.startswith("```json"):
#                 response = response[7:]
#             elif response.startswith("```"):
#                 response = response[3:]
#             if response.endswith("```"):
#                 response = response[:-3]
            
#             entities = json.loads(response)
            
#             # Add entity IDs and validate structure
#             validated_entities = []
#             for entity in entities:
#                 if "name" in entity and entity["name"].strip():
#                     entity_id = hashlib.sha1(
#                         f"{entity['name']}_{entity.get('type', 'OTHER')}".encode()
#                     ).hexdigest()[:16]
#                     entity["entity_id"] = f"ent_{entity_id}"
#                     entity["type"] = entity.get("type", "OTHER")
#                     entity["description"] = entity.get("description", "")
#                     validated_entities.append(entity)
            
#             logger.info(f"Extracted {len(validated_entities)} entities")
#             return validated_entities
            
#         except json.JSONDecodeError as e:
#             logger.error(f"JSON decode error in entity extraction: {e}")
#             logger.error(f"Response was: {response}")
#             return []
#         except Exception as e:
#             logger.error(f"Error extracting entities: {e}")
#             return []
    
#     def extract_relationships(self, text: str, entities: List[Dict]) -> List[Dict[str, Any]]:
#         """Extract relationships between entities using OpenAI"""
#         try:
#             if len(entities) < 2:  # Need at least 2 entities for relationships
#                 return []
                
#             entity_names = [e["name"] for e in entities]
#             response = self.relationship_chain.run(
#                 text=text, 
#                 entities=", ".join(entity_names)
#             )
            
#             logger.debug(f"Relationship extraction response: {response}")
            
#             response = response.strip()
#             if response.startswith("```json"):
#                 response = response[7:]
#             elif response.startswith("```"):
#                 response = response[3:]
#             if response.endswith("```"):
#                 response = response[:-3]
            
#             relationships = json.loads(response)
            
#             # Add relationship IDs and map to entity IDs
#             validated_relationships = []
#             for rel in relationships:
#                 if all(key in rel for key in ["source", "target", "type"]):
#                     rel_id = hashlib.sha1(
#                         f"{rel['source']}_{rel['type']}_{rel['target']}".encode()
#                     ).hexdigest()[:16]
#                     rel["rel_id"] = f"rel_{rel_id}"
                    
#                     # Find source and target entity IDs
#                     source_ent = next((e for e in entities if e["name"] == rel["source"]), None)
#                     target_ent = next((e for e in entities if e["name"] == rel["target"]), None)
                    
#                     if source_ent and target_ent:
#                         rel["source_id"] = source_ent["entity_id"]
#                         rel["target_id"] = target_ent["entity_id"]
#                         rel["description"] = rel.get("description", "")
#                         validated_relationships.append(rel)
            
#             logger.info(f"Extracted {len(validated_relationships)} relationships")
#             return validated_relationships
            
#         except json.JSONDecodeError as e:
#             logger.error(f"JSON decode error in relationship extraction: {e}")
#             logger.error(f"Response was: {response}")
#             return []
#         except Exception as e:
#             logger.error(f"Error extracting relationships: {e}")
#             return []
    
#     def process_chunk(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
#         """Process a single chunk to extract entities and relationships"""
#         text = chunk["text"]
        
#         logger.info(f"Extracting entities from chunk {chunk['chunk_id']}")
#         entities = self.extract_entities(text)
        
#         relationships = []
#         if entities:
#             logger.info(f"Extracting relationships from chunk {chunk['chunk_id']}")
#             relationships = self.extract_relationships(text, entities)
        
#         # Create chunk-entity mappings
#         chunk_entities = [
#             {
#                 "chunk_id": chunk["chunk_id"],
#                 "entity_id": entity["entity_id"]
#             }
#             for entity in entities
#         ]
        
#         return {
#             "chunk": chunk,
#             "entities": entities,
#             "relationships": relationships,
#             "chunk_entities": chunk_entities
#         }


import os
import logging
import hashlib
import json
from typing import List, Dict, Any
import openai
from dotenv import load_dotenv

# Load environment variables
load_dotenv('.env', override=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize OpenAI API key
openai.api_key = os.getenv("OPENAI_API_KEY")


class EntityRelationshipExtractor:
    def __init__(self, model_name: str = "gpt-4", temperature: float = 0.5):
        self.model_name = model_name
        self.temperature = temperature

    def _call_openai(self, prompt: str) -> str:
        """Internal helper to call OpenAI Chat API"""
        try:
            response = openai.ChatCompletion.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"OpenAI API call failed: {e}")
            return ""

    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities from text using OpenAI directly"""
        if len(text.strip()) < 10:
            return []

        prompt = f"""
        Analyze the following text and extract all important entities. 
        For each entity, provide:
        - name: The exact name of the entity
        - description: Brief description or context
        - type: Type of entities based on text alone.

        Text: {text}

        Return ONLY a JSON array format without any additional text:
        [
          {{"name": "entity_name", "type": "ENTITY_TYPE", "description": "entity_description"}}
        ]
        """
        response = self._call_openai(prompt)
        if not response:
            return []

        # Clean JSON if code blocks exist
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        elif response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]

        try:
            entities = json.loads(response)
        except json.JSONDecodeError:
            logger.error(f"JSON decode error: {response}")
            return []

        validated_entities = []
        for entity in entities:
            if "name" in entity and entity["name"].strip():
                entity_id = hashlib.sha1(
                    f"{entity['name']}_{entity.get('type', 'OTHER')}".encode()
                ).hexdigest()[:16]
                entity["entity_id"] = f"ent_{entity_id}"
                entity["type"] = entity.get("type", "OTHER")
                entity["description"] = entity.get("description", "")
                validated_entities.append(entity)

        logger.info(f"Extracted {len(validated_entities)} entities")
        return validated_entities

    def extract_relationships(self, text: str, entities: List[Dict]) -> List[Dict[str, Any]]:
        """Extract relationships between entities using OpenAI"""
        if len(entities) < 2:
            return []

        entity_names = [e["name"] for e in entities]
        prompt = f"""
        Analyze the following text and identify relationships between the entities.

        Text: {text}

        Available entities: {', '.join(entity_names)}

        For each relationship, provide:
        - source: The source entity name
        - target: The target entity name
        - type: Type of relationship based on the text and entities
        - description: Brief description of the relationship

        Return ONLY a JSON array format without any additional text:
        [
          {{"source": "source_entity", "target": "target_entity", "type": "RELATIONSHIP_TYPE", "description": "relationship_desc"}}
        ]
        """
        response = self._call_openai(prompt)
        if not response:
            return []

        # Clean JSON if code blocks exist
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        elif response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]

        try:
            relationships = json.loads(response)
        except json.JSONDecodeError:
            logger.error(f"JSON decode error: {response}")
            return []

        validated_relationships = []
        for rel in relationships:
            if all(k in rel for k in ["source", "target", "type"]):
                rel_id = hashlib.sha1(
                    f"{rel['source']}_{rel['type']}_{rel['target']}".encode()
                ).hexdigest()[:16]
                rel["rel_id"] = f"rel_{rel_id}"

                # Map to entity IDs
                source_ent = next((e for e in entities if e["name"] == rel["source"]), None)
                target_ent = next((e for e in entities if e["name"] == rel["target"]), None)
                if source_ent and target_ent:
                    rel["source_id"] = source_ent["entity_id"]
                    rel["target_id"] = target_ent["entity_id"]
                    rel["description"] = rel.get("description", "")
                    validated_relationships.append(rel)

        logger.info(f"Extracted {len(validated_relationships)} relationships")
        return validated_relationships

    def process_chunk(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single chunk to extract entities and relationships"""
        text = chunk.get("text", "")
        chunk_id = chunk.get("chunk_id", "unknown")

        logger.info(f"Extracting entities from chunk {chunk_id}")
        entities = self.extract_entities(text)

        relationships = []
        if entities:
            logger.info(f"Extracting relationships from chunk {chunk_id}")
            relationships = self.extract_relationships(text, entities)

        chunk_entities = [
            {"chunk_id": chunk_id, "entity_id": e["entity_id"]}
            for e in entities
        ]

        return {
            "chunk": chunk,
            "entities": entities,
            "relationships": relationships,
            "chunk_entities": chunk_entities
        }
