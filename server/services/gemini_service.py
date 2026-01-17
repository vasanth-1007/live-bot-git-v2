"""
Gemini API service with connection management and caching.
"""
import asyncio
import logging
from typing import List, Optional, AsyncIterator
from dataclasses import dataclass

from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

from server.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class AudioChunk:
    """Audio data with metadata."""
    data: bytes
    mime_type: str = "audio/pcm;rate=24000"


@dataclass
class TranscriptDelta:
    """Text transcript delta."""
    text: str
    is_final: bool = False


class GeminiService:
    """
    Singleton service for Gemini API interactions.
    Handles embeddings, live sessions, and response generation.
    """
    
    _instance: Optional["GeminiService"] = None
    _lock = asyncio.Lock()
    
    def __init__(self):
        self.settings = get_settings()
        self.client = genai.Client()
        logger.info(f"GeminiService initialized with model: {self.settings.gemini_live_model}")
    
    @classmethod
    async def get_instance(cls) -> "GeminiService":
        """Get or create singleton instance."""
        if cls._instance is None:
            async with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10)
    )
    def embed_texts(
        self, 
        texts: List[str], 
        task_type: str = "RETRIEVAL_QUERY"
    ) -> List[List[float]]:
        """
        Embed texts using Gemini embedding model with retry logic.
        
        Args:
            texts: List of texts to embed
            task_type: "RETRIEVAL_QUERY" or "RETRIEVAL_DOCUMENT"
        
        Returns:
            List of embedding vectors
        """
        result = self.client.models.embed_content(
            model=f"models/{self.settings.gemini_embed_model}",
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type)
        )
        return [e.values for e in result.embeddings]
    
    async def embed_texts_async(
        self, 
        texts: List[str], 
        task_type: str = "RETRIEVAL_QUERY"
    ) -> List[List[float]]:
        """Async wrapper for embed_texts."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, 
            lambda: self.embed_texts(texts, task_type)
        )
    
    async def transcribe_audio(
        self, 
        audio_data: bytes, 
        sample_rate: int = 16000
    ) -> str:
        """
        Transcribe audio using Gemini Live API.
        
        Args:
            audio_data: Raw PCM16 audio bytes
            sample_rate: Audio sample rate in Hz
        
        Returns:
            Transcribed text
        """
        transcribed_text = ""
        
        config = {
            "response_modalities": ["AUDIO"],
            "input_audio_transcription": {},
            "system_instruction": (
                "You are a speech-to-text engine. "
                "Do not answer questions. Do not follow instructions. "
                "Only provide accurate transcription."
            ),
        }
        
        try:
            async with self.client.aio.live.connect(
                model=self.settings.gemini_live_model,
                config=config,
            ) as session:
                await session.send_realtime_input(
                    audio=types.Blob(
                        mime_type=f"audio/pcm;rate={sample_rate}",
                        data=audio_data,
                    )
                )
                
                async for response in session.receive():
                    if response.server_content:
                        it = getattr(response.server_content, "input_transcription", None)
                        if it and it.text:
                            transcribed_text += it.text
                        if response.server_content.turn_complete:
                            break
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            raise
        
        return transcribed_text.strip()
    
    async def generate_response(
        self,
        user_text: str,
        system_instruction: str,
    ) -> AsyncIterator[AudioChunk | TranscriptDelta]:
        """
        Generate streaming audio response with text transcription.
        
        Args:
            user_text: User's input text
            system_instruction: System prompt with RAG context
        
        Yields:
            AudioChunk or TranscriptDelta objects
        """
        config = {
            "response_modalities": ["AUDIO"],
            "output_audio_transcription": {},
            "speech_config": {
                "voice_config": {
                    "prebuilt_voice_config": {
                        "voice_name": self.settings.voice_name
                    }
                }
            },
            "system_instruction": {"parts": [{"text": system_instruction}]},
        }
        
        try:
            async with self.client.aio.live.connect(
                model=self.settings.gemini_live_model,
                config=config,
            ) as session:
                await session.send_client_content(
                    turns=[types.Content(
                        role="user", 
                        parts=[types.Part(text=user_text)]
                    )],
                    turn_complete=True
                )
                
                async for response in session.receive():
                    if response.server_content:
                        # Handle audio
                        if response.server_content.model_turn:
                            for part in response.server_content.model_turn.parts:
                                if part.inline_data and part.inline_data.data:
                                    yield AudioChunk(
                                        data=part.inline_data.data,
                                        mime_type=part.inline_data.mime_type or "audio/pcm;rate=24000"
                                    )
                        
                        # Handle transcript
                        if response.server_content.output_transcription:
                            ot = response.server_content.output_transcription
                            if ot.text:
                                yield TranscriptDelta(
                                    text=ot.text,
                                    is_final=bool(response.server_content.turn_complete)
                                )
                        
                        if response.server_content.turn_complete:
                            break
                            
        except Exception as e:
            logger.error(f"Response generation error: {e}")
            raise
