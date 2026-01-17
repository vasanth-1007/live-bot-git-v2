"""
Gemini Live + Weaviate RAG Server
Optimized for performance and reliability.
"""
import asyncio
import json
import logging
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from server.config import get_settings
from server.services import GeminiService, WeaviateService
from server.services.gemini_service import AudioChunk, TranscriptDelta
from server.rag.prompts import build_context, build_system_prompt

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("gemini-live-rag")

# ─────────────────────────────────────────────────────────────────────────────
# Globals
# ─────────────────────────────────────────────────────────────────────────────
settings = get_settings()
WEB_DIR = Path(__file__).parent / "web"

# Services (initialized during lifespan)
gemini_service: Optional[GeminiService] = None
weaviate_service: Optional[WeaviateService] = None


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan
# ─────────────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global gemini_service, weaviate_service
    
    logger.info("Starting services...")
    
    try:
        # Initialize services
        weaviate_service = await WeaviateService.get_instance()
        gemini_service = await GeminiService.get_instance()
        
        logger.info("All services started successfully ✓")
        yield
        
    finally:
        # Cleanup
        if weaviate_service:
            weaviate_service.close()
        logger.info("Services shut down")


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Gemini Live RAG",
    description="Voice & Text Chat with Knowledge Base",
    version="2.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "weaviate": weaviate_service.client.is_ready() if weaviate_service else False,
    }


# ─────────────────────────────────────────────────────────────────────────────
# RAG Retrieval
# ─────────────────────────────────────────────────────────────────────────────
async def retrieve_context(query: str) -> tuple[str, list[dict]]:
    """Retrieve context from Weaviate using hybrid search."""
    if not weaviate_service or not gemini_service:
        return "(Services not available)", []
    
    try:
        # Get query embedding
        query_vector = (await gemini_service.embed_texts_async([query]))[0]
        
        # Retrieve from Weaviate
        chunks = weaviate_service.retrieve(
            query=query,
            query_vector=query_vector,
            top_k=settings.top_k,
        )
        
        # Build context
        context, sources = build_context(chunks, settings.max_context_chars)
        logger.info(f"Retrieved {len(chunks)} chunks for: {query[:50]}...")
        
        return context, sources
        
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        return "(Error retrieving context)", []


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket Handler
# ─────────────────────────────────────────────────────────────────────────────
@app.websocket("/ws/chat")
async def websocket_chat(ws: WebSocket):
    await ws.accept()
    logger.info("WebSocket connected")
    
    audio_buffer = bytearray()
    is_recording = False
    input_sample_rate = 16000
    
    try:
        while True:
            message = await ws.receive()
            
            # Binary data (audio)
            if "bytes" in message:
                if is_recording:
                    audio_buffer.extend(message["bytes"])
                continue
            
            # JSON message
            if "text" in message:
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    await ws.send_json({"type": "error", "message": "Invalid JSON"})
                    continue
                
                msg_type = data.get("type")
                
                if msg_type == "audio_start":
                    is_recording = True
                    audio_buffer.clear()
                    input_sample_rate = data.get("sample_rate_hz", 16000)
                    logger.info(f"Recording started at {input_sample_rate}Hz")
                
                elif msg_type == "audio_end":
                    is_recording = False
                    logger.info(f"Recording ended: {len(audio_buffer)} bytes")
                    
                    if len(audio_buffer) > 0:
                        await handle_audio_turn(
                            ws, 
                            bytes(audio_buffer), 
                            input_sample_rate
                        )
                    audio_buffer.clear()
                
                elif msg_type == "user_message":
                    text = data.get("text", "").strip()
                    if text:
                        await handle_text_turn(ws, text)
                
                elif msg_type == "ping":
                    await ws.send_json({"type": "pong"})
    
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}\n{traceback.format_exc()}")
        try:
            await ws.send_json({"type": "error", "message": str(e)})
        except:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# Text Turn Handler
# ─────────────────────────────────────────────────────────────────────────────
async def handle_text_turn(ws: WebSocket, user_text: str):
    logger.info(f"Text turn: {user_text[:100]}...")
    
    # RAG retrieval
    context, sources = await retrieve_context(user_text)
    system_prompt = build_system_prompt(context)
    
    await ws.send_json({"type": "assistant_start"})
    
    full_text = ""
    
    try:
        async for chunk in gemini_service.generate_response(user_text, system_prompt):
            if isinstance(chunk, AudioChunk):
                await ws.send_json({
                    "type": "assistant_audio_format",
                    "mime_type": chunk.mime_type,
                })
                await ws.send_bytes(chunk.data)
            
            elif isinstance(chunk, TranscriptDelta):
                full_text += chunk.text
                await ws.send_json({
                    "type": "assistant_delta",
                    "delta": chunk.text,
                })
        
        await ws.send_json({
            "type": "assistant_done",
            "text": full_text or "(Voice response sent)",
            "sources": sources,
        })
        
    except Exception as e:
        logger.error(f"Generation error: {e}\n{traceback.format_exc()}")
        await ws.send_json({
            "type": "assistant_done",
            "text": f"Sorry, I encountered an error: {str(e)}",
            "sources": sources,
        })


# ─────────────────────────────────────────────────────────────────────────────
# Audio Turn Handler
# ─────────────────────────────────────────────────────────────────────────────
async def handle_audio_turn(ws: WebSocket, audio_data: bytes, sample_rate: int):
    logger.info(f"Audio turn: {len(audio_data)} bytes at {sample_rate}Hz")
    
    await ws.send_json({"type": "assistant_start"})
    
    # Step 1: Transcription
    try:
        transcribed_text = await gemini_service.transcribe_audio(audio_data, sample_rate)
        logger.info(f"Transcribed: {transcribed_text[:100]}...")
        
        await ws.send_json({
            "type": "user_transcript",
            "text": transcribed_text,
        })
        
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        await ws.send_json({
            "type": "assistant_done",
            "text": "I couldn't understand the audio. Please try again.",
            "sources": [],
        })
        return
    
    if not transcribed_text.strip():
        await ws.send_json({
            "type": "assistant_done",
            "text": "I didn't catch that. Could you please repeat?",
            "sources": [],
        })
        return
    
    # Step 2: RAG Retrieval
    context, sources = await retrieve_context(transcribed_text)
    system_prompt = build_system_prompt(context)
    
    # Step 3: Generate Response
    full_text = ""
    
    try:
        async for chunk in gemini_service.generate_response(transcribed_text, system_prompt):
            if isinstance(chunk, AudioChunk):
                await ws.send_json({
                    "type": "assistant_audio_format",
                    "mime_type": chunk.mime_type,
                })
                await ws.send_bytes(chunk.data)
            
            elif isinstance(chunk, TranscriptDelta):
                full_text += chunk.text
                await ws.send_json({
                    "type": "assistant_delta",
                    "delta": chunk.text,
                })
        
        await ws.send_json({
            "type": "assistant_done",
            "text": full_text or "(Voice response sent)",
            "sources": sources,
        })
        
    except Exception as e:
        logger.error(f"Response generation error: {e}\n{traceback.format_exc()}")
        await ws.send_json({
            "type": "assistant_done",
            "text": f"Sorry, I encountered an error generating the response.",
            "sources": sources,
        })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "server.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,
    )
