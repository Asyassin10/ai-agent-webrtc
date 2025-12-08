"""
Harvard Voice Assistant v2 - Optimized for Speed & Weak VPS
Features:
- Streaming LLM responses (Groq - very fast)
- Smart conversation detection (greetings, thanks, small talk)
- Barge-in support
- Optimized for French
- Lightweight models
"""

import sys
import argparse
import numpy as np
import scipy.signal
import asyncio
import aiohttp
import requests
import json
import re
from typing import Generator, AsyncGenerator
from collections import deque
import threading
import queue

from fastrtc import ReplyOnPause, Stream, get_tts_model, KokoroTTSOptions
from faster_whisper import WhisperModel
from loguru import logger
import edge_tts
import miniaudio
from qdrant_client import QdrantClient

# ============================================
# CONFIGURATION
# ============================================
LANGUAGE = "fr"
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "harvard"
TOP_K = 3  # Reduced for speed

# Groq API - MUCH faster than OpenRouter
GROQ_API_KEY = ""  # Add your Groq API key
GROQ_MODEL = "llama-3.1-8b-instant"  # Fast and smart
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# Embedding - keep OpenRouter for embeddings (or use local)
OPENROUTER_API_KEY = ""
EMBEDDING_MODEL = "openai/text-embedding-3-small"  # Smaller = faster
OPENROUTER_EMBEDDING_URL = "https://openrouter.ai/api/v1/embeddings"

# ============================================
# Smart Conversation Patterns
# ============================================
CONVERSATION_PATTERNS = {
    "greetings": {
        "patterns": [
            r"^(bonjour|salut|bonsoir|coucou|allo|allô|hey|hi|hello)[\s!.,]*$",
            r"^(bonjour|salut|bonsoir)[\s]+(tout le monde|claude|assistant)?[\s!.,]*$",
        ],
        "response": "Bonjour! Je suis votre assistant Harvard. Comment puis-je vous aider aujourd'hui?"
    },
    "thanks": {
        "patterns": [
            r"^(merci|merci beaucoup|merci bien|thanks|thank you)[\s!.,]*$",
            r"^(je te remercie|je vous remercie)[\s!.,]*$",
            r"^(c'est gentil|très gentil)[\s!.,]*$",
        ],
        "response": "Je vous en prie! N'hésitez pas si vous avez d'autres questions sur Harvard."
    },
    "goodbye": {
        "patterns": [
            r"^(au revoir|à bientôt|bye|goodbye|salut|ciao|à plus)[\s!.,]*$",
            r"^(bonne journée|bonne soirée|bonne nuit)[\s!.,]*$",
        ],
        "response": "Au revoir! Bonne journée et n'hésitez pas à revenir si vous avez des questions sur Harvard."
    },
    "how_are_you": {
        "patterns": [
            r"^(ça va|comment ça va|comment vas-tu|comment allez-vous|how are you)[\s?!.,]*$",
            r"^(tu vas bien|vous allez bien)[\s?!.,]*$",
        ],
        "response": "Je vais très bien, merci! Je suis prêt à répondre à vos questions sur Harvard. Que souhaitez-vous savoir?"
    },
    "what_can_you_do": {
        "patterns": [
            r"(que peux-tu faire|qu'est-ce que tu peux faire|what can you do)",
            r"(tu fais quoi|c'est quoi ton rôle|tu sers à quoi)",
            r"(aide-moi|help|comment tu peux m'aider)",
        ],
        "response": "Je suis votre assistant spécialisé sur l'Université Harvard. Je peux vous renseigner sur les programmes d'études, les admissions, la vie sur le campus, les frais de scolarité, les bourses, et bien plus encore. Posez-moi vos questions!"
    },
    "affirmative": {
        "patterns": [
            r"^(oui|ouais|ok|okay|d'accord|parfait|super|génial|cool|bien)[\s!.,]*$",
            r"^(c'est bon|c'est bien|c'est parfait|très bien|excellent)[\s!.,]*$",
        ],
        "response": "Parfait! Y a-t-il autre chose que vous aimeriez savoir sur Harvard?"
    },
    "negative": {
        "patterns": [
            r"^(non|non merci|pas maintenant|rien)[\s!.,]*$",
        ],
        "response": "D'accord! N'hésitez pas si vous avez des questions plus tard."
    },
    "unclear": {
        "patterns": [
            r"^(quoi|hein|pardon|comment|répète)[\s?!.,]*$",
            r"^(je n'ai pas compris|j'ai pas compris)[\s?!.,]*$",
        ],
        "response": "Excusez-moi, pourriez-vous reformuler votre question? Je suis là pour vous aider avec vos questions sur Harvard."
    }
}

# ============================================
# Language Configuration (French optimized)
# ============================================
LANGUAGE_CONFIG = {
    "fr": {
        "whisper_lang": "fr",
        "whisper_model": "small",  # Good balance for French
        "tts_voice": "ff_siwis",
        "tts_lang": "fr-fr",
        "tts_engine": "kokoro",
        "edge_voice": "fr-FR-DeniseNeural",
        "system_prompt": """Tu es l'assistant vocal de l'Université Harvard. Tu réponds UNIQUEMENT en français, de manière concise et naturelle.

RÈGLES IMPORTANTES:
1. Utilise UNIQUEMENT les informations du contexte fourni
2. Si l'information n'est pas dans le contexte, dis simplement: "Je n'ai pas cette information dans ma base Harvard."
3. Réponds en 1-2 phrases maximum - c'est une conversation vocale
4. Sois naturel et conversationnel
5. Pas d'emojis, pas de listes à puces
6. Ne répète jamais la question""",
    },
    "en": {
        "whisper_lang": "en",
        "whisper_model": "small",
        "tts_voice": "af_heart",
        "tts_lang": "en-us",
        "tts_engine": "kokoro",
        "edge_voice": "en-US-JennyNeural",
        "system_prompt": """You are Harvard's voice assistant. Answer ONLY in English, concisely and naturally.

RULES:
1. Use ONLY information from the provided context
2. If info not in context, say: "I don't have that information in my Harvard database."
3. Answer in 1-2 sentences max - this is a voice conversation
4. Be natural and conversational
5. No emojis, no bullet points
6. Never repeat the question""",
    },
}

# ============================================
# Initialize
# ============================================
config = LANGUAGE_CONFIG[LANGUAGE]
qdrant_client = None
stt_model = None
kokoro_model = None
kokoro_options = None

# For barge-in support
is_speaking = False
should_stop = False

logger.remove(0)
logger.add(sys.stderr, level="DEBUG")


def init_qdrant():
    """Initialize Qdrant connection"""
    global qdrant_client
    try:
        qdrant_client = QdrantClient(url=QDRANT_URL)
        # Test connection
        qdrant_client.get_collections()
        logger.info(f"📚 Connected to Qdrant at {QDRANT_URL}")
        return True
    except Exception as e:
        logger.warning(f"⚠️ Qdrant not available: {e}")
        logger.warning("⚠️ Running without RAG - will use LLM knowledge only")
        return False


def load_models():
    """Load STT and TTS models"""
    global stt_model, kokoro_model, kokoro_options, config
    
    # Load Whisper - optimized for weak VPS
    whisper_model_name = config["whisper_model"]
    logger.info(f"🎤 Loading Whisper model: {whisper_model_name}")
    
    stt_model = WhisperModel(
        whisper_model_name,
        device="cpu",
        compute_type="int8",  # Fastest on CPU
        num_workers=2,  # Limit for weak VPS
    )
    logger.info("🎤 Whisper loaded (CPU int8)")
    
    # Load Kokoro TTS if needed
    if config["tts_engine"] == "kokoro":
        logger.info("🔊 Loading Kokoro TTS...")
        kokoro_model = get_tts_model()
        kokoro_options = KokoroTTSOptions(
            voice=config["tts_voice"],
            speed=1.1,  # Slightly faster for responsiveness
            lang=config["tts_lang"]
        )
        logger.info("🔊 Kokoro TTS loaded")


def detect_conversation_type(text: str) -> tuple[str, str] | None:
    """
    Detect if text is small talk / greeting / thanks etc.
    Returns (type, response) or None if it's a real question
    """
    text_clean = text.lower().strip()
    text_clean = re.sub(r'[.!?,;:]+$', '', text_clean)  # Remove trailing punctuation
    
    for conv_type, data in CONVERSATION_PATTERNS.items():
        for pattern in data["patterns"]:
            if re.match(pattern, text_clean, re.IGNORECASE):
                logger.debug(f"💬 Detected conversation type: {conv_type}")
                return (conv_type, data["response"])
    
    return None


def get_embedding(text: str) -> list[float] | None:
    """Get embedding from OpenRouter API"""
    if not OPENROUTER_API_KEY:
        logger.warning("⚠️ No OpenRouter API key for embeddings")
        return None
        
    try:
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }
        
        data = {
            "model": EMBEDDING_MODEL,
            "input": text,
            "encoding_format": "float"
        }
        
        response = requests.post(
            OPENROUTER_EMBEDDING_URL,
            headers=headers,
            json=data,
            timeout=5  # Fast timeout
        )
        response.raise_for_status()
        
        result = response.json()
        return result["data"][0]["embedding"]
    except Exception as e:
        logger.error(f"❌ Embedding error: {e}")
        return None


def retrieve_context(query: str, top_k: int = TOP_K) -> tuple[str, int]:
    """Retrieve relevant chunks from Qdrant"""
    if not qdrant_client:
        return "", 0
    
    try:
        # Get query embedding
        query_embedding = get_embedding(query)
        if not query_embedding:
            return "", 0
        
        # Search Qdrant
        results = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            limit=top_k
        )
        
        # Filter by relevance score
        relevant_results = [r for r in results.points if r.score > 0.45]
        
        if not relevant_results:
            return "", 0
        
        # Build context
        context_parts = []
        for i, result in enumerate(relevant_results):
            text = result.payload.get("text", "")
            score = result.score
            context_parts.append(text)
            logger.debug(f"📄 Chunk {i+1} (score: {score:.2f})")
        
        return "\n\n".join(context_parts), len(relevant_results)
    
    except Exception as e:
        logger.error(f"❌ Qdrant error: {e}")
        return "", 0


def stream_groq_response(system_prompt: str, user_message: str) -> Generator[str, None, None]:
    """Stream response from Groq API - very fast!"""
    global should_stop
    
    if not GROQ_API_KEY:
        yield "Erreur: clé API Groq non configurée."
        return
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {GROQ_API_KEY}",
    }
    
    data = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "max_tokens": 150,  # Short for voice
        "temperature": 0.7,
        "stream": True,
    }
    
    try:
        response = requests.post(
            GROQ_URL,
            headers=headers,
            json=data,
            stream=True,
            timeout=10
        )
        response.raise_for_status()
        
        for line in response.iter_lines():
            if should_stop:
                logger.debug("🛑 Stopping LLM stream (barge-in)")
                break
                
            if line:
                line = line.decode('utf-8')
                if line.startswith('data: '):
                    line = line[6:]
                    if line == '[DONE]':
                        break
                    try:
                        chunk = json.loads(line)
                        delta = chunk['choices'][0]['delta']
                        if 'content' in delta:
                            yield delta['content']
                    except json.JSONDecodeError:
                        continue
    
    except Exception as e:
        logger.error(f"❌ Groq error: {e}")
        yield "Désolé, une erreur s'est produite."


def stream_tts_kokoro(text: str) -> Generator[tuple[int, np.ndarray], None, None]:
    """Stream TTS using Kokoro"""
    global should_stop
    
    for audio_chunk in kokoro_model.stream_tts_sync(text, options=kokoro_options):
        if should_stop:
            logger.debug("🛑 Stopping TTS (barge-in)")
            break
        yield audio_chunk


def stream_tts_edge(text: str, voice: str) -> Generator[tuple[int, np.ndarray], None, None]:
    """Stream TTS using Edge TTS"""
    global should_stop
    
    async def generate():
        communicate = edge_tts.Communicate(text, voice)
        audio_data = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_data += chunk["data"]
        return audio_data
    
    try:
        audio_data = asyncio.run(generate())
        
        # Decode MP3
        decoded = miniaudio.decode(audio_data, output_format=miniaudio.SampleFormat.SIGNED16)
        samples = np.array(decoded.samples, dtype=np.int16)
        
        # Convert to mono if stereo
        if decoded.nchannels == 2:
            samples = samples.reshape(-1, 2).mean(axis=1).astype(np.int16)
        
        # Resample to 24000 Hz
        if decoded.sample_rate != 24000:
            num_samples = int(len(samples) * 24000 / decoded.sample_rate)
            samples = scipy.signal.resample(samples, num_samples).astype(np.int16)
        
        # Yield in chunks
        chunk_size = 24000 // 10  # 100ms chunks
        for i in range(0, len(samples), chunk_size):
            if should_stop:
                logger.debug("🛑 Stopping TTS (barge-in)")
                break
            chunk = samples[i:i + chunk_size]
            yield (24000, chunk)
    
    except Exception as e:
        logger.error(f"❌ Edge TTS error: {e}")


def process_with_streaming_tts(text: str) -> Generator[tuple[int, np.ndarray], None, None]:
    """Process text through TTS with streaming"""
    global is_speaking
    
    is_speaking = True
    
    try:
        if config["tts_engine"] == "kokoro":
            yield from stream_tts_kokoro(text)
        else:
            yield from stream_tts_edge(text, config["edge_voice"])
    finally:
        is_speaking = False


def echo(audio):
    """Main audio processing function with barge-in support"""
    global config, should_stop, is_speaking
    
    # Barge-in: if we're speaking and new audio comes in, stop
    if is_speaking:
        should_stop = True
        logger.debug("🛑 Barge-in detected!")
        # Small delay to let TTS stop
        import time
        time.sleep(0.1)
        should_stop = False
    
    sample_rate, audio_data = audio
    
    # Convert to float32
    if audio_data.dtype == np.int16:
        audio_float = audio_data.astype(np.float32) / 32768.0
    elif audio_data.dtype == np.float32:
        audio_float = audio_data
    else:
        audio_float = audio_data.astype(np.float32)
    
    # Handle shape
    if len(audio_float.shape) > 1:
        if audio_float.shape[0] == 1:
            audio_float = audio_float[0]
        elif audio_float.shape[1] == 1:
            audio_float = audio_float[:, 0]
        else:
            audio_float = audio_float.mean(axis=0)
    
    # Resample to 16000 Hz for Whisper
    if sample_rate != 16000:
        num_samples = int(len(audio_float) * 16000 / sample_rate)
        audio_float = scipy.signal.resample(audio_float, num_samples)
    
    # Transcribe with faster-whisper
    segments, info = stt_model.transcribe(
        audio_float,
        language=config["whisper_lang"],
        vad_filter=True,
        beam_size=3,  # Reduced for speed
        best_of=3,
    )
    transcript = " ".join([s.text for s in segments]).strip()
    
    # Skip empty transcripts
    if not transcript or len(transcript) < 2:
        return
    
    # Clean up common transcription artifacts
    transcript = re.sub(r'^[\s.…]+', '', transcript)
    transcript = re.sub(r'[\s.…]+$', '', transcript)
    
    if not transcript or transcript in ["...", ".", "..", "…", "-"]:
        return
    
    logger.info(f"🎤 '{transcript}'")
    
    # Check for small talk / greetings first
    conv_result = detect_conversation_type(transcript)
    if conv_result:
        conv_type, response = conv_result
        logger.info(f"💬 {conv_type} → responding directly")
        yield from process_with_streaming_tts(response)
        return
    
    # Real question - use RAG
    logger.debug("🔍 Searching knowledge base...")
    context, num_chunks = retrieve_context(transcript)
    
    if num_chunks > 0:
        logger.info(f"📚 Found {num_chunks} relevant chunks")
        user_message = f"""CONTEXTE HARVARD:
{context}

QUESTION: {transcript}

Réponds en utilisant UNIQUEMENT le contexte ci-dessus."""
    else:
        logger.info("📚 No relevant context found")
        user_message = f"""QUESTION: {transcript}

AUCUN CONTEXTE DISPONIBLE dans la base Harvard. 
Informe poliment l'utilisateur que tu n'as pas cette information."""
    
    # Stream LLM response and TTS together
    logger.debug("🤖 Streaming response...")
    
    # Collect response for TTS
    full_response = ""
    for chunk in stream_groq_response(config["system_prompt"], user_message):
        if should_stop:
            break
        full_response += chunk
    
    if full_response and not should_stop:
        logger.info(f"🤖 '{full_response}'")
        yield from process_with_streaming_tts(full_response)


def create_stream():
    """Create FastRTC stream"""
    return Stream(
        ReplyOnPause(
            echo,
            min_pause_duration=0.5,  # Faster response trigger
        ),
        modality="audio",
        mode="send-receive"
    )


# ============================================
# Main
# ============================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Harvard Voice Assistant v2")
    parser.add_argument("--phone", action="store_true", help="Use FastRTC phone")
    parser.add_argument("--lang", choices=["en", "fr"], default="fr", help="Language")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    args = parser.parse_args()
    
    # Set language
    LANGUAGE = args.lang
    config = LANGUAGE_CONFIG[LANGUAGE]
    
    # Initialize
    init_qdrant()
    load_models()
    
    logger.info("=" * 50)
    logger.info(f"🌍 Language: {LANGUAGE.upper()}")
    logger.info(f"🎤 STT: Whisper {config['whisper_model']}")
    logger.info(f"🔊 TTS: {config['tts_engine']}")
    logger.info(f"🤖 LLM: Groq {GROQ_MODEL}")
    logger.info("=" * 50)
    
    stream = create_stream()
    
    if args.phone:
        logger.info("📞 Launching phone interface...")
        stream.fastphone()
    else:
        logger.info("🌐 Launching web UI...")
        stream.ui.launch(server_name="0.0.0.0", server_port=args.port)