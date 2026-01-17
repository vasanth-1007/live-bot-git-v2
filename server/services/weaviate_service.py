"""
Weaviate service with connection pooling and optimized retrieval.
"""
import asyncio
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from functools import lru_cache

import weaviate
from weaviate.classes.init import Auth, AdditionalConfig, Timeout
from weaviate.classes.query import MetadataQuery

from server.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """Retrieved document chunk with metadata."""
    text: str
    score: Optional[float]
    distance: Optional[float]
    properties: Dict[str, Any]
    
    @property
    def text_preview(self) -> str:
        """Get truncated text preview."""
        return self.text[:200] + "..." if len(self.text) > 200 else self.text


class WeaviateService:
    """
    Singleton service for Weaviate interactions.
    Maintains persistent connection with health checks.
    """
    
    _instance: Optional["WeaviateService"] = None
    _lock = asyncio.Lock()
    
    def __init__(self):
        self.settings = get_settings()
        self.client: Optional[weaviate.WeaviateClient] = None
        self._connect()
    
    def _connect(self):
        """Establish connection to Weaviate."""
        timeout_config = AdditionalConfig(
            timeout=Timeout(init=30, query=60, insert=120)
        )
        
        auth = (
            Auth.api_key(self.settings.weaviate_api_key) 
            if self.settings.weaviate_api_key 
            else None
        )
        
        if self.settings.is_weaviate_cloud:
            self.client = weaviate.connect_to_weaviate_cloud(
                cluster_url=self.settings.weaviate_url,
                auth_credentials=auth,
                additional_config=timeout_config,
                skip_init_checks=False,
            )
        else:
            self.client = weaviate.connect_to_custom(
                http_host=self.settings.http_host,
                http_port=self.settings.http_port,
                http_secure=self.settings.http_secure,
                grpc_host=self.settings.grpc_host,
                grpc_port=self.settings.grpc_port,
                grpc_secure=self.settings.grpc_secure,
                auth_credentials=auth,
                additional_config=timeout_config,
                skip_init_checks=False,
            )
        
        if not self.client.is_ready():
            raise RuntimeError("Weaviate connection failed - server not ready")
        
        logger.info(
            f"WeaviateService connected to "
            f"{'cloud' if self.settings.is_weaviate_cloud else 'local'} instance"
        )
    
    @classmethod
    async def get_instance(cls) -> "WeaviateService":
        """Get or create singleton instance."""
        if cls._instance is None:
            async with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance
    
    def close(self):
        """Close the Weaviate connection."""
        if self.client:
            try:
                self.client.close()
                logger.info("WeaviateService connection closed")
            except Exception as e:
                logger.error(f"Error closing Weaviate connection: {e}")
    
    def _get_collection(self):
        """Get collection with optional tenant support."""
        collection = self.client.collections.get(self.settings.weaviate_collection)
        if self.settings.weaviate_tenant:
            collection = collection.with_tenant(self.settings.weaviate_tenant)
        return collection
    
    def retrieve(
        self, 
        query: str, 
        query_vector: List[float],
        top_k: Optional[int] = None
    ) -> List[RetrievedChunk]:
        """
        Perform hybrid search with pre-computed query vector.
        
        Args:
            query: Search query text (for BM25 component)
            query_vector: Pre-computed embedding vector
            top_k: Number of results to return
        
        Returns:
            List of RetrievedChunk objects
        """
        if top_k is None:
            top_k = self.settings.top_k
        
        collection = self._get_collection()
        return_props = list(dict.fromkeys([
            self.settings.weaviate_text_property
        ] + self.settings.extra_properties))
        
        meta = MetadataQuery(score=True, distance=True)
        
        # Build query arguments
        query_kwargs = {
            "query": query,
            "vector": query_vector,
            "limit": top_k,
            "return_properties": return_props,
            "return_metadata": meta,
        }
        
        if self.settings.weaviate_target_vector:
            query_kwargs["target_vector"] = self.settings.weaviate_target_vector
        
        try:
            # Try hybrid search first
            results = collection.query.hybrid(**query_kwargs)
        except Exception as e:
            logger.warning(f"Hybrid search failed, falling back to BM25: {e}")
            # Fallback to BM25
            results = collection.query.bm25(
                query=query,
                limit=top_k,
                return_properties=return_props,
                return_metadata=meta,
            )
        
        return self._parse_results(results.objects)
    
    def _parse_results(self, objects) -> List[RetrievedChunk]:
        """Parse Weaviate response objects into RetrievedChunk list."""
        chunks = []
        text_prop = self.settings.weaviate_text_property
        
        for obj in objects:
            props = obj.properties or {}
            text = props.get(text_prop)
            
            # Fallback: find any non-empty string property
            if not isinstance(text, str) or not text.strip():
                for v in props.values():
                    if isinstance(v, str) and v.strip():
                        text = v
                        break
            
            if not text or not text.strip():
                continue
            
            md = getattr(obj, "metadata", None)
            chunks.append(RetrievedChunk(
                text=text.strip(),
                score=getattr(md, "score", None),
                distance=getattr(md, "distance", None),
                properties=props,
            ))
        
        return chunks
