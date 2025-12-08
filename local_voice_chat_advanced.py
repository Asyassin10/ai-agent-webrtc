import sys
import argparse
import numpy as np
import scipy.signal
import io
import asyncio
import requests
import json

from fastrtc import ReplyOnPause, Stream, get_tts_model, KokoroTTSOptions
from faster_whisper import WhisperModel
from loguru import logger
import edge_tts
import miniaudio
from qdrant_client import QdrantClient

# ============================================
# CONFIGURATION
# ============================================
LANGUAGE = "ar"
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "harvard"
TOP_K = 5

# OpenRouter API
OPENROUTER_API_KEY = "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"
OPENROUTER_MODEL = "openai/gpt-4o-mini"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# OpenRouter Embedding
EMBEDDING_MODEL = "openai/text-embedding-3-large"
OPENROUTER_EMBEDDING_URL = "https://openrouter.ai/api/v1/embeddings"

# ============================================
# Language configurations
# ============================================
LANGUAGE_CONFIG = {
    "en": {
        "whisper_lang": "en",
        "whisper_model": "small",
        "tts_voice": "af_heart",
        "tts_lang": "en-us",
        "tts_engine": "kokoro",
        "edge_voice": "en-US-JennyNeural",
        "system_prompt": """You are Harvard assistant. Answer in English.

IF context provided below: answer directly using the context information.
IF no context provided: say "I don't have that information in my Harvard knowledge base."

Be concise (2-3 sentences max). No emojis.""",
    },
    "fr": {
        "whisper_lang": "fr",
        "whisper_model": "small",
        "tts_voice": "ff_siwis",
        "tts_lang": "fr-fr",
        "tts_engine": "kokoro",
        "edge_voice": "fr-FR-DeniseNeural",
        "system_prompt": """Tu es l'assistant de Harvard. Réponds uniquement en français.

        Tu dois répondre **uniquement en utilisant le contexte fourni ci-dessous**. 
        Si la réponse n'est pas dans le contexte, dis: "Je n'ai pas cette information dans ma base de connaissances Harvard."

        Sois concis (2-3 phrases maximum). Pas d'emojis.""",
    },
        

    "ar": {
        "whisper_lang": "ar",
        "whisper_model": "large-v3",
        "tts_voice": None,
        "tts_lang": None,
        "tts_engine": "edge",
        "edge_voice": "ar-SA-ZariyahNeural",
        "system_prompt": """أنت مساعد هارفارد. أجب بالعربية.

إذا كان السياق مقدماً: أجب مباشرة باستخدام معلومات السياق.
إذا لم يكن هناك سياق: قل "ليس لدي هذه المعلومات في قاعدة معرفتي عن هارفارد."

كن موجزاً (2-3 جمل كحد أقصى). بدون رموز تعبيرية.""",
    },
}

# Get current language config
config = LANGUAGE_CONFIG[LANGUAGE]

# Initialize Qdrant client
qdrant_client = QdrantClient(url=QDRANT_URL)
logger.info(f"📚 Connected to Qdrant at {QDRANT_URL}")

# Faster Whisper STT - will be loaded based on language
stt_model = None

# Kokoro TTS (for English and French)
kokoro_model = None
kokoro_options = None

logger.remove(0)
logger.add(sys.stderr, level="DEBUG")


def load_models_for_language(lang_config):
    """Load STT and TTS models for the selected language"""
    global stt_model, kokoro_model, kokoro_options
    
    # Load Whisper model based on language
    whisper_model_name = lang_config["whisper_model"]
    logger.info(f"🎤 Loading Whisper model: {whisper_model_name}")
    
    if whisper_model_name == "large-v3":
        # Large model for Arabic - use GPU if available, else CPU with int8
        try:
            stt_model = WhisperModel(whisper_model_name, device="cuda", compute_type="float16")
            logger.info("🎤 Using GPU for Whisper large-v3")
        except:
            stt_model = WhisperModel(whisper_model_name, device="cpu", compute_type="int8")
            logger.info("🎤 Using CPU for Whisper large-v3 (slower)")
    else:
        stt_model = WhisperModel(whisper_model_name, device="cpu", compute_type="int8")
    
    # Load TTS if kokoro
    if lang_config["tts_engine"] == "kokoro":
        kokoro_model = get_tts_model()
        kokoro_options = KokoroTTSOptions(
            voice=lang_config["tts_voice"],
            speed=1.0,
            lang=lang_config["tts_lang"]
        )


def get_embedding(text: str) -> list[float]:
    """Get embedding from OpenRouter API"""
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    
    data = {
        "model": EMBEDDING_MODEL,
        "input": text,
        "encoding_format": "float"
    }
    
    response = requests.post(OPENROUTER_EMBEDDING_URL, headers=headers, json=data)
    response.raise_for_status()
    
    result = response.json()
    return result["data"][0]["embedding"]


def is_greeting(text: str) -> bool:
    """Check if the text is a greeting"""
    greetings = [
        # English
        "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
        "greetings", "howdy", "what's up", "sup",
        # French
        "bonjour", "salut", "bonsoir", "coucou", "allo", "allô",
        # Arabic
        "مرحبا", "مرحبًا", "أهلا", "أهلاً", "السلام عليكم", "صباح الخير", 
        "مساء الخير", "هلا", "اهلين", "أهلين"
    ]
    text_lower = text.lower().strip()
    
    # Check if it's exactly a greeting or starts with one
    if text_lower in greetings:
        return True
    
    for greeting in greetings:
        if text_lower.startswith(greeting + " ") or text_lower.startswith(greeting):
            if len(text_lower) < len(greeting) + 10:  # Allow short additions like "hi there"
                return True
    
    return False


def retrieve_context(query: str, top_k: int = TOP_K) -> tuple[str, int]:
    """Retrieve relevant chunks from Qdrant. Returns (context, num_chunks)"""
    # Get query embedding
    query_embedding = get_embedding(query)
    
    # Search Qdrant
    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k
    )
    
    # Filter by relevance score (only keep good matches)
    relevant_results = [r for r in results.points if r.score > 0.5]
    
    if not relevant_results:
        return "", 0
    
    # Build context from results
    context_parts = []
    for i, result in enumerate(relevant_results):
        source = result.payload.get("source", "unknown")
        text = result.payload.get("text", "")
        score = result.score
        context_parts.append(f"[Source: {source}]\n{text}")
        logger.debug(f"📄 Retrieved chunk {i+1} from {source} (score: {score:.2f})")
    
    return "\n\n---\n\n".join(context_parts), len(relevant_results)


def chat_openrouter(system_prompt: str, user_message: str) -> str:
    """Call OpenRouter API"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    }
    
    data = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "max_tokens": 300,
        "temperature": 0.7,
    }
    
    response = requests.post(OPENROUTER_URL, headers=headers, json=data)
    response.raise_for_status()
    
    result = response.json()
    return result["choices"][0]["message"]["content"]


def edge_tts_to_chunks(text, voice):
    """Convert Edge TTS audio to chunks for streaming"""
    
    async def generate():
        communicate = edge_tts.Communicate(text, voice)
        audio_data = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_data += chunk["data"]
        return audio_data
    
    # Run async
    audio_data = asyncio.run(generate())
    
    # Decode MP3 using miniaudio
    decoded = miniaudio.decode(audio_data, output_format=miniaudio.SampleFormat.SIGNED16)
    samples = np.array(decoded.samples, dtype=np.int16)
    
    # Convert to mono if stereo
    if decoded.nchannels == 2:
        samples = samples.reshape(-1, 2).mean(axis=1).astype(np.int16)
    
    # Resample to 24000 Hz if needed
    if decoded.sample_rate != 24000:
        num_samples = int(len(samples) * 24000 / decoded.sample_rate)
        samples = scipy.signal.resample(samples, num_samples).astype(np.int16)
    
    # Yield in chunks (100ms each)
    chunk_size = 24000 // 10
    for i in range(0, len(samples), chunk_size):
        chunk = samples[i:i + chunk_size]
        yield (24000, chunk)


def echo(audio):
    global config, kokoro_model, kokoro_options, stt_model
    
    sample_rate, audio_data = audio
    
    # Convert to float32
    if audio_data.dtype == np.int16:
        audio_float = audio_data.astype(np.float32) / 32768.0
    elif audio_data.dtype == np.float32:
        audio_float = audio_data
    else:
        audio_float = audio_data.astype(np.float32)
    
    # Handle shape - faster-whisper expects (samples,) 1D array
    if len(audio_float.shape) > 1:
        if audio_float.shape[0] == 1:
            audio_float = audio_float[0]
        elif audio_float.shape[1] == 1:
            audio_float = audio_float[:, 0]
        else:
            audio_float = audio_float.mean(axis=0)
    
    # Resample to 16000 Hz if needed (Whisper expects 16kHz)
    if sample_rate != 16000:
        num_samples = int(len(audio_float) * 16000 / sample_rate)
        audio_float = scipy.signal.resample(audio_float, num_samples)
    
    # Transcribe
    segments, _ = stt_model.transcribe(
        audio_float,
        language=config["whisper_lang"],
        vad_filter=True,
        beam_size=5,
        best_of=5
    )
    transcript = " ".join([s.text for s in segments]).strip()
    
    # Skip empty or invalid transcripts
    if not transcript or transcript in ["...", ".", "..", "…"] or len(transcript) < 2:
        logger.debug(f"🎤 Skipping empty/invalid transcript: '{transcript}'")
        return
    
    logger.debug(f"🎤 Transcript: {transcript}")
    
    # Check if it's a greeting - skip RAG for greetings
    if is_greeting(transcript):
        logger.debug("👋 Detected greeting - responding directly without RAG")
        
        # Create greeting-specific message
        greeting_responses = {
            "en": "Hello! I'm your Harvard University assistant. How can I help you today? You can ask me about admissions, programs, campus life, or anything else about Harvard.",
            "fr": "Bonjour! Je suis votre assistant de l'Université Harvard. Comment puis-je vous aider aujourd'hui? Vous pouvez me poser des questions sur les admissions, les programmes, la vie sur le campus ou tout ce qui concerne Harvard.",
            "ar": "مرحباً! أنا مساعدك في جامعة هارفارد. كيف يمكنني مساعدتك اليوم؟ يمكنك أن تسألني عن القبول أو البرامج أو الحياة في الحرم الجامعي أو أي شيء آخر عن هارفارد."
        }
        
        response_text = greeting_responses.get(LANGUAGE, greeting_responses["en"])
        logger.debug(f"🤖 Greeting response: {response_text}")
        
    else:
        # Retrieve context from Qdrant for non-greeting queries
        logger.debug("🔍 Searching Qdrant for relevant context...")
        context, num_chunks = retrieve_context(transcript)
        logger.debug(f"📚 Retrieved {num_chunks} relevant chunks")
        
        # Build prompt based on whether we have context
        if num_chunks == 0:
            user_message = f"""Question: {transcript}

        AUCUN CONTEXTE DISPONIBLE."""
        else:
            user_message = f"""CONTEXTE:
        {context}

        Question: {transcript}"""
        
        # Call OpenRouter
        logger.debug("🤖 Calling OpenRouter API...")
        response_text = chat_openrouter(config["system_prompt"], user_message)
        logger.debug(f"🤖 Response: {response_text}")
    
    # Use appropriate TTS engine
    if config["tts_engine"] == "edge":
        for audio_chunk in edge_tts_to_chunks(response_text, config["edge_voice"]):
            yield audio_chunk
    else:
        for audio_chunk in kokoro_model.stream_tts_sync(response_text, options=kokoro_options):
            yield audio_chunk


def create_stream():
    return Stream(ReplyOnPause(echo), modality="audio", mode="send-receive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Harvard Voice Assistant - RAG with OpenRouter")
    parser.add_argument(
        "--phone",
        action="store_true",
        help="Launch with FastRTC phone interface",
    )
    parser.add_argument(
        "--lang",
        choices=["en", "fr", "ar"],
        default=None,
        help="Language: en (English), fr (French), ar (Arabic)",
    )
    args = parser.parse_args()
    
    # Override language from command line if provided
    if args.lang:
        LANGUAGE = args.lang
        config = LANGUAGE_CONFIG[LANGUAGE]
    
    # Load models for selected language
    load_models_for_language(config)
    
    logger.info(f"🌍 Language: {LANGUAGE.upper()}")
    logger.info(f"🎤 Whisper model: {config['whisper_model']}")
    logger.info(f"🔊 TTS Engine: {config['tts_engine']}")
    logger.info(f"🤖 LLM: {OPENROUTER_MODEL}")
    logger.info(f"📊 Embedding: {EMBEDDING_MODEL}")

    stream = create_stream()

    if args.phone:
        logger.info("Launching with FastRTC phone interface...")
        stream.fastphone()
    else:
        logger.info("Launching with Gradio UI...")
        stream.ui.launch(server_name="0.0.0.0", server_port=7860)