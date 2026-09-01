"""
LiveDub Server — Real-time streaming transcription + translation pipeline.

Uses whisper_streaming (ufal/whisper_streaming) for incremental STT with
LocalAgreement policy and Silero VAD, plus NLLB-200 for sentence-gated
translation.
"""

import os
import re
import io
import json
import time
import asyncio
import logging
import tempfile
import subprocess
import numpy as np
from collections import deque

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

logger = logging.getLogger("tabtongue")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------------------------------------------------------------------------
# Model Loading (runs once at startup)
# ---------------------------------------------------------------------------

# -- Whisper (via whisper_streaming) --
from whisper_online import FasterWhisperASR, VACOnlineASRProcessor, OnlineASRProcessor

class CPUFasterWhisperASR(FasterWhisperASR):
    """Override FasterWhisperASR to force CPU + int8 (upstream defaults to CUDA)."""
    def load_model(self, modelsize=None, cache_dir=None, model_dir=None):
        from faster_whisper import WhisperModel
        if model_dir is not None:
            model_size_or_path = model_dir
        elif modelsize is not None:
            model_size_or_path = modelsize
        else:
            raise ValueError("modelsize or model_dir parameter must be set")
        model = WhisperModel(model_size_or_path, device="cpu", compute_type="int8", download_root=cache_dir)
        return model

WHISPER_MODEL_SIZE = "base"
logger.info(f"Loading FasterWhisperASR model '{WHISPER_MODEL_SIZE}' on CPU (int8)...")
# We create a *template* ASR; each session reuses the loaded model.
_template_asr = CPUFasterWhisperASR(lan="auto", modelsize=WHISPER_MODEL_SIZE)
_template_asr.use_vad()
logger.info("Whisper model loaded via whisper_streaming (CPU/int8).")

# -- NLLB-200 --
NLLB_MODEL = "facebook/nllb-200-distilled-600M"
logger.info(f"Loading NLLB translation model '{NLLB_MODEL}'...")
nllb_tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL)
nllb_model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL)
logger.info("NLLB model loaded.")


# ---------------------------------------------------------------------------
# Dynamic Whisper→NLLB language code mapping (200+ languages)
# ---------------------------------------------------------------------------

def _build_whisper_to_nllb_map(tokenizer):
    """
    Build a comprehensive mapping from Whisper's ISO 639-1 language codes
    to NLLB's FLORES-200 codes by reading the tokenizer's special tokens.
    """
    # Extract all FLORES codes from the tokenizer vocabulary
    flores_codes = set()
    for token in tokenizer.all_special_tokens:
        # FLORES codes look like "eng_Latn", "hin_Deva" etc.
        if re.match(r'^[a-z]{3}_[A-Z][a-z]{3}$', token):
            flores_codes.add(token)

    # ISO 639-1 → ISO 639-3 partial mapping (Whisper uses 639-1, NLLB uses 639-3)
    # This covers all 99 languages Whisper supports
    iso1_to_iso3 = {
        "af": "afr", "am": "amh", "ar": "arb", "as": "asm", "az": "azj",
        "ba": "bak", "be": "bel", "bg": "bul", "bn": "ben", "bo": "bod",
        "br": "bre", "bs": "bos", "ca": "cat", "cs": "ces", "cy": "cym",
        "da": "dan", "de": "deu", "el": "ell", "en": "eng", "es": "spa",
        "et": "est", "eu": "eus", "fa": "pes", "fi": "fin", "fo": "fao",
        "fr": "fra", "gl": "glg", "gu": "guj", "ha": "hau", "haw": "haw",
        "he": "heb", "hi": "hin", "hr": "hrv", "ht": "hat", "hu": "hun",
        "hy": "hye", "id": "ind", "is": "isl", "it": "ita", "ja": "jpn",
        "jw": "jav", "ka": "kat", "kk": "kaz", "km": "khm", "kn": "kan",
        "ko": "kor", "la": "lat", "lb": "ltz", "ln": "lin", "lo": "lao",
        "lt": "lit", "lv": "lvs", "mg": "plt", "mi": "mri", "mk": "mkd",
        "ml": "mal", "mn": "khk", "mr": "mar", "ms": "zsm", "mt": "mlt",
        "my": "mya", "ne": "npi", "nl": "nld", "nn": "nno", "no": "nob",
        "oc": "oci", "pa": "pan", "pl": "pol", "ps": "pbt", "pt": "por",
        "ro": "ron", "ru": "rus", "sa": "san", "sd": "snd", "si": "sin",
        "sk": "slk", "sl": "slv", "sn": "sna", "so": "som", "sq": "als",
        "sr": "srp", "su": "sun", "sv": "swe", "sw": "swh", "ta": "tam",
        "te": "tel", "tg": "tgk", "th": "tha", "tk": "tuk", "tl": "tgl",
        "tr": "tur", "tt": "tat", "uk": "ukr", "ur": "urd", "uz": "uzn",
        "vi": "vie", "yi": "yid", "yo": "yor", "zh": "zho",
    }

    # Common script suffixes for ISO 639-3 codes
    iso3_to_script = {
        "afr": "Latn", "amh": "Ethi", "arb": "Arab", "asm": "Beng", "azj": "Latn",
        "bak": "Cyrl", "bel": "Cyrl", "bul": "Cyrl", "ben": "Beng", "bod": "Tibt",
        "bre": "Latn", "bos": "Latn", "cat": "Latn", "ces": "Latn", "cym": "Latn",
        "dan": "Latn", "deu": "Latn", "ell": "Grek", "eng": "Latn", "spa": "Latn",
        "est": "Latn", "eus": "Latn", "pes": "Arab", "fin": "Latn", "fao": "Latn",
        "fra": "Latn", "glg": "Latn", "guj": "Gujr", "hau": "Latn", "heb": "Hebr",
        "hin": "Deva", "hrv": "Latn", "hat": "Latn", "hun": "Latn", "hye": "Armn",
        "ind": "Latn", "isl": "Latn", "ita": "Latn", "jpn": "Jpan", "jav": "Latn",
        "kat": "Geor", "kaz": "Cyrl", "khm": "Khmr", "kan": "Knda", "kor": "Hang",
        "lin": "Latn", "lao": "Laoo", "lit": "Latn", "lvs": "Latn", "plt": "Latn",
        "mkd": "Cyrl", "mal": "Mlym", "khk": "Cyrl", "mar": "Deva", "zsm": "Latn",
        "mlt": "Latn", "mya": "Mymr", "npi": "Deva", "nld": "Latn", "nno": "Latn",
        "nob": "Latn", "oci": "Latn", "pan": "Guru", "pol": "Latn", "pbt": "Arab",
        "por": "Latn", "ron": "Latn", "rus": "Cyrl", "san": "Deva", "snd": "Arab",
        "sin": "Sinh", "slk": "Latn", "slv": "Latn", "sna": "Latn", "som": "Latn",
        "als": "Latn", "srp": "Cyrl", "sun": "Latn", "swe": "Latn", "swh": "Latn",
        "tam": "Taml", "tel": "Telu", "tgk": "Cyrl", "tha": "Thai", "tuk": "Latn",
        "tgl": "Latn", "tur": "Latn", "tat": "Cyrl", "ukr": "Cyrl", "urd": "Arab",
        "uzn": "Latn", "vie": "Latn", "yid": "Hebr", "yor": "Latn", "zho": "Hans",
    }

    mapping = {}
    unmapped = []
    for iso1, iso3 in iso1_to_iso3.items():
        script = iso3_to_script.get(iso3)
        if script:
            flores = f"{iso3}_{script}"
            if flores in flores_codes:
                mapping[iso1] = flores
            else:
                unmapped.append((iso1, flores))
        else:
            unmapped.append((iso1, f"{iso3}_???"))

    if unmapped:
        logger.warning(f"Unmapped Whisper→NLLB codes: {unmapped}")

    logger.info(f"Built Whisper→NLLB mapping with {len(mapping)} entries.")
    return mapping


WHISPER_TO_NLLB = _build_whisper_to_nllb_map(nllb_tokenizer)


# ---------------------------------------------------------------------------
# Build target language list from NLLB tokenizer for the frontend
# ---------------------------------------------------------------------------

def _build_nllb_language_list(tokenizer):
    """Extract all supported FLORES language codes from the NLLB tokenizer."""
    langs = []
    for token in tokenizer.all_special_tokens:
        if re.match(r'^[a-z]{3}_[A-Z][a-z]{3}$', token):
            langs.append(token)
    langs.sort()
    return langs

NLLB_LANGUAGES = _build_nllb_language_list(nllb_tokenizer)

# Human-readable names for common languages (used in frontend dropdown)
LANG_DISPLAY_NAMES = {
    "eng_Latn": "English", "fra_Latn": "French", "deu_Latn": "German",
    "hin_Deva": "Hindi", "tam_Taml": "Tamil", "tel_Telu": "Telugu",
    "spa_Latn": "Spanish", "por_Latn": "Portuguese", "ita_Latn": "Italian",
    "rus_Cyrl": "Russian", "jpn_Jpan": "Japanese", "kor_Hang": "Korean",
    "zho_Hans": "Chinese (Simplified)", "zho_Hant": "Chinese (Traditional)",
    "arb_Arab": "Arabic", "ben_Beng": "Bengali", "urd_Arab": "Urdu",
    "tha_Thai": "Thai", "vie_Latn": "Vietnamese", "ind_Latn": "Indonesian",
    "msa_Latn": "Malay", "tur_Latn": "Turkish", "pol_Latn": "Polish",
    "nld_Latn": "Dutch", "swe_Latn": "Swedish", "dan_Latn": "Danish",
    "nob_Latn": "Norwegian", "fin_Latn": "Finnish", "ell_Grek": "Greek",
    "ces_Latn": "Czech", "ron_Latn": "Romanian", "hun_Latn": "Hungarian",
    "bul_Cyrl": "Bulgarian", "ukr_Cyrl": "Ukrainian", "cat_Latn": "Catalan",
    "heb_Hebr": "Hebrew", "mal_Mlym": "Malayalam", "kan_Knda": "Kannada",
    "guj_Gujr": "Gujarati", "mar_Deva": "Marathi", "pan_Guru": "Punjabi",
    "npi_Deva": "Nepali", "sin_Sinh": "Sinhala", "mya_Mymr": "Myanmar",
    "khm_Khmr": "Khmer", "lao_Laoo": "Lao", "amh_Ethi": "Amharic",
    "swh_Latn": "Swahili", "hau_Latn": "Hausa", "yor_Latn": "Yoruba",
    "som_Latn": "Somali", "afr_Latn": "Afrikaans",
}


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

def translate_text(text, source_nllb_code, target_nllb_code):
    """Translate text from source language to target language using NLLB-200."""
    try:
        nllb_tokenizer.src_lang = source_nllb_code
        inputs = nllb_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        translated_tokens = nllb_model.generate(
            **inputs,
            forced_bos_token_id=nllb_tokenizer.convert_tokens_to_ids(target_nllb_code),
            max_new_tokens=64,
        )
        return nllb_tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
    except Exception as e:
        logger.error(f"Translation error: {e}", exc_info=True)
        return text  # Fallback: return original text


# ---------------------------------------------------------------------------
# Audio Decoding (WebM/Opus → PCM float32 @ 16kHz)
# ---------------------------------------------------------------------------

def decode_full_stream(webm_bytes, prev_sample_count=0):
    """
    Decode an accumulated WebM/Opus byte stream into float32 PCM at 16kHz mono.
    Returns (new_pcm_samples, total_sample_count).
    """
    # Keep stream buffer lean for low latency decoding
    data_to_decode = webm_bytes
    if len(webm_bytes) > 500000:
        # Keep header (first 4KB) + last 250KB of stream data
        data_to_decode = webm_bytes[:4096] + webm_bytes[-250000:]

    try:
        process = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0",
                "-f", "s16le",       # raw signed 16-bit little-endian PCM
                "-acodec", "pcm_s16le",
                "-ar", "16000",      # 16kHz
                "-ac", "1",          # mono
                "pipe:1"
            ],
            input=data_to_decode,
            capture_output=True,
            timeout=3,
        )
        if process.returncode != 0:
            return None, prev_sample_count

        pcm_data = np.frombuffer(process.stdout, dtype=np.int16)
        total_samples = len(pcm_data)
        if total_samples <= prev_sample_count:
            return None, prev_sample_count

        # Extract only the NEW PCM samples added since last decode
        new_samples = pcm_data[prev_sample_count:]
        return new_samples.astype(np.float32) / 32768.0, total_samples
    except Exception as e:
        logger.error(f"Stream decode error: {e}")
        return None, prev_sample_count


# ---------------------------------------------------------------------------
# Language Locking
# ---------------------------------------------------------------------------

class LanguageLocker:
    """
    Locks the detected source language after consistent confident detection.
    Prevents mid-session flips (e.g., Hindi misdetected as English).
    """

    def __init__(self, lock_threshold=0.7, lock_after_n=3, unlock_threshold=0.3, unlock_after_n=3):
        self.lock_threshold = lock_threshold
        self.lock_after_n = lock_after_n
        self.unlock_threshold = unlock_threshold
        self.unlock_after_n = unlock_after_n

        self.locked_lang = None
        self.is_locked = False
        self.detection_history = deque(maxlen=10)
        self.low_confidence_streak = 0
        self.manual_override = None  # Set by user

    def set_manual_override(self, lang_code):
        """User explicitly sets the source language."""
        if lang_code == "auto":
            self.manual_override = None
            self.is_locked = False
            self.locked_lang = None
            self.detection_history.clear()
        else:
            self.manual_override = lang_code
            self.locked_lang = lang_code
            self.is_locked = True

    def update(self, detected_lang, confidence):
        """Feed a new detection. Returns the language to use."""
        if self.manual_override:
            return self.manual_override

        self.detection_history.append((detected_lang, confidence))

        if self.is_locked:
            # Check for unlock condition: sustained low confidence
            if confidence < self.unlock_threshold:
                self.low_confidence_streak += 1
                if self.low_confidence_streak >= self.unlock_after_n:
                    logger.info(f"Unlocking language (confidence dropped). Was: {self.locked_lang}")
                    self.is_locked = False
                    self.locked_lang = None
                    self.low_confidence_streak = 0
                    self.detection_history.clear()
            else:
                self.low_confidence_streak = 0
            return self.locked_lang

        # Try to lock: check if we have consistent high-confidence detections
        if len(self.detection_history) >= self.lock_after_n:
            recent = list(self.detection_history)[-self.lock_after_n:]
            langs = [l for l, c in recent]
            confs = [c for l, c in recent]
            # All same language and average confidence above threshold
            if len(set(langs)) == 1 and (sum(confs) / len(confs)) >= self.lock_threshold:
                self.locked_lang = langs[0]
                self.is_locked = True
                logger.info(f"Locked source language: {self.locked_lang} (avg conf: {sum(confs)/len(confs):.2f})")
                return self.locked_lang

        return detected_lang

    def get_status(self):
        return {
            "lang": self.locked_lang or (self.detection_history[-1][0] if self.detection_history else None),
            "is_locked": self.is_locked,
            "confidence": self.detection_history[-1][1] if self.detection_history else 0,
        }


# ---------------------------------------------------------------------------
# Sentence Buffer (gates NLLB calls on sentence completion)
# ---------------------------------------------------------------------------

# Regex for sentence-ending punctuation across scripts
SENTENCE_END_RE = re.compile(r'[.!?。！？।॥\u0964\u0965]\s*$')

class SentenceBuffer:
    """
    Accumulates committed words/phrases from Whisper and flushes complete
    sentences for translation.
    """

    def __init__(self):
        self.buffer = ""
        self.pending_sentences = []

    def add_text(self, text):
        """Add committed text from Whisper. Returns list of complete sentences."""
        if not text:
            return []

        self.buffer += text
        return self._extract_sentences()

    def flush(self):
        """Force-flush any remaining text as a sentence (e.g., on VAD pause)."""
        if self.buffer.strip():
            sent = self.buffer.strip()
            self.buffer = ""
            return [sent]
        return []

    def _extract_sentences(self):
        """Split buffer on sentence boundaries and return complete sentences."""
        sentences = []
        # Split on sentence-ending punctuation
        parts = re.split(r'([.!?。！？।॥]\s*)', self.buffer)

        if len(parts) > 1:
            reassembled = ""
            for i, part in enumerate(parts):
                reassembled += part
                if i % 2 == 1:
                    sentences.append(reassembled.strip())
                    reassembled = ""
            self.buffer = reassembled

        # Low-latency optimization: if buffer has 4 or more words, flush as sentence
        words = self.buffer.strip().split()
        if len(words) >= 4:
            sentences.append(self.buffer.strip())
            self.buffer = ""

        return sentences


# ---------------------------------------------------------------------------
# Session-level streaming pipeline
# ---------------------------------------------------------------------------

class StreamingSession:
    """
    Per-WebSocket-connection state for the streaming transcription + translation
    pipeline.
    """

    MAX_BACKLOG_SECONDS = 10.0
    SAMPLE_RATE = 16000

    def __init__(self):
        self.target_lang = "eng_Latn"
        self.lang_locker = LanguageLocker()
        self.sentence_buffer = SentenceBuffer()

        # Create a per-session ASR processor.
        # We reuse the loaded model from the template ASR but create a fresh
        # processor instance for isolation.
        self.asr = _template_asr
        self.processor = VACOnlineASRProcessor(
            online_chunk_size=0.5,  # process every 0.5s of buffered audio
            asr=self.asr,
        )

        self.audio_buffer_seconds = 0.0
        self.last_process_time = time.time()
        self.chunk_count = 0
        self.total_audio_seconds = 0.0
        self.webm_stream = bytearray()
        self.decoded_sample_count = 0

    def reset_processor(self):
        """Reset the streaming processor state (e.g., after backpressure drop)."""
        try:
            self.processor.init()
        except Exception as e:
            logger.error(f"Error resetting processor: {e}")

    async def process_audio(self, audio_bytes, websocket):
        """
        Full pipeline: decode → VAD+STT → language lock → sentence buffer → translate → send.
        """
        # Accumulate stream bytes for complete container parsing
        self.webm_stream.extend(audio_bytes)

        # 1. Decode accumulated stream → get ONLY new PCM float32 samples
        pcm, self.decoded_sample_count = decode_full_stream(
            bytes(self.webm_stream), prev_sample_count=self.decoded_sample_count
        )
        if pcm is None or len(pcm) == 0:
            return

        chunk_duration = len(pcm) / self.SAMPLE_RATE
        self.total_audio_seconds += chunk_duration
        self.chunk_count += 1

        # 2. Backpressure check: if inference is falling behind, drop stale audio
        time_since_last = time.time() - self.last_process_time
        if time_since_last > self.MAX_BACKLOG_SECONDS and self.chunk_count > 5:
            logger.warning(
                f"Backpressure: {time_since_last:.1f}s behind. "
                f"Dropping stale audio, keeping last 3s."
            )
            self.reset_processor()
            # Only keep the last 3 seconds of the current chunk
            keep_samples = min(len(pcm), self.SAMPLE_RATE * 3)
            pcm = pcm[-keep_samples:]

        # 3. Feed audio to the streaming processor
        try:
            self.processor.insert_audio_chunk(pcm)
        except Exception as e:
            logger.error(f"Error inserting audio chunk: {e}", exc_info=True)
            return

        # 4. Run incremental STT
        try:
            committed = self.processor.process_iter()  # (beg, end, "text")
        except Exception as e:
            logger.error(f"STT process_iter error: {e}", exc_info=True)
            await self._send_error(websocket, f"Transcription error: {str(e)}")
            return
        finally:
            self.last_process_time = time.time()

        # 5. Get interim (unconfirmed) text
        try:
            interim = self.processor.to_flush(
                self.processor.online.transcript_buffer.complete()
            ) if hasattr(self.processor, 'online') else (None, None, "")
        except Exception:
            interim = (None, None, "")

        # 6. Send interim update to frontend
        interim_text = interim[2] if interim else ""
        if interim_text.strip():
            await self._send_interim(websocket, interim_text)

        # 7. Process committed text
        committed_text = committed[2] if committed else ""
        if not committed_text.strip():
            return

        # 8. Language detection/locking
        # whisper_streaming handles language detection internally via FasterWhisperASR.
        # We extract the detected language from the ASR's info.
        # Since we're using auto-detection, we track it via committed text patterns.
        # For the language locker, we piggyback on the ASR's detected language.
        detected_lang = self._get_detected_language()
        confidence = 0.8  # whisper_streaming doesn't expose per-chunk confidence easily
        source_whisper_code = self.lang_locker.update(detected_lang, confidence)

        # Update the ASR's language if locked
        if self.lang_locker.is_locked and source_whisper_code:
            self.asr.original_language = source_whisper_code

        # Send language status to frontend
        lang_status = self.lang_locker.get_status()
        await self._send_lang_status(websocket, lang_status)

        # 9. Sentence-gated translation
        source_nllb = WHISPER_TO_NLLB.get(source_whisper_code)

        # Feed committed text to sentence buffer
        complete_sentences = self.sentence_buffer.add_text(committed_text)

        for sentence in complete_sentences:
            await self._translate_and_send(websocket, sentence, source_nllb, is_final=True)

    async def handle_vad_pause(self, websocket):
        """Called when the processor signals end-of-utterance. Flush sentence buffer."""
        remaining = self.sentence_buffer.flush()
        source_whisper_code = self.lang_locker.locked_lang or self._get_detected_language()
        source_nllb = WHISPER_TO_NLLB.get(source_whisper_code) if source_whisper_code else None

        for sentence in remaining:
            await self._translate_and_send(websocket, sentence, source_nllb, is_final=True)

    async def _translate_and_send(self, websocket, source_text, source_nllb, is_final=True):
        """Translate a complete sentence and send it to the frontend."""
        if not source_text.strip():
            return

        # Skip translation if source == target, or source language unknown
        if not source_nllb or source_nllb == self.target_lang:
            await websocket.send_json({
                "type": "caption",
                "source": source_text,
                "translated": source_text,
                "is_final": is_final,
                "detected_lang": self.lang_locker.get_status().get("lang", "?"),
                "locked_lang": self.lang_locker.locked_lang,
            })
            logger.info(f"[same-lang] {source_text}")
            return

        # Run translation (blocking — runs in the event loop since it's CPU-bound)
        try:
            translated = await asyncio.get_event_loop().run_in_executor(
                None, translate_text, source_text, source_nllb, self.target_lang
            )
        except Exception as e:
            logger.error(f"Translation failed: {e}", exc_info=True)
            translated = source_text  # fallback

        detected = self.lang_locker.get_status().get("lang", "?")
        logger.info(f"[{detected} → {self.target_lang}] {source_text} → {translated}")

        await websocket.send_json({
            "type": "caption",
            "source": source_text,
            "translated": translated,
            "is_final": is_final,
            "detected_lang": detected,
            "locked_lang": self.lang_locker.locked_lang,
        })

    async def _send_interim(self, websocket, text):
        """Send interim (unconfirmed) transcription to frontend."""
        try:
            await websocket.send_json({
                "type": "interim",
                "source": text,
                "is_final": False,
            })
        except Exception:
            pass

    async def _send_lang_status(self, websocket, status):
        """Send language detection status to frontend."""
        try:
            await websocket.send_json({
                "type": "lang_detected",
                "lang": status.get("lang"),
                "confidence": round(status.get("confidence", 0), 2),
                "is_locked": status.get("is_locked", False),
            })
        except Exception:
            pass

    async def _send_error(self, websocket, message):
        """Send an error message to the frontend without killing the session."""
        try:
            await websocket.send_json({
                "type": "status",
                "status": "error",
                "message": message,
            })
        except Exception:
            pass

    def _get_detected_language(self):
        """Best-effort extraction of the detected language from the ASR."""
        # FasterWhisperASR stores original_language; if "auto", the transcribe
        # call detects it, but whisper_streaming doesn't expose it cleanly per-chunk.
        # We fall back to the original_language which gets updated after locking.
        lang = self.asr.original_language
        return lang if lang else "en"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def get_index():
    template_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    if not os.path.exists(template_path):
        return HTMLResponse(content="<h3>templates/index.html not found!</h3>", status_code=404)
    with open(template_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content, status_code=200)


@app.get("/api/languages")
async def get_languages():
    """Return the full list of supported NLLB target languages for the frontend."""
    result = []
    for code in NLLB_LANGUAGES:
        result.append({
            "code": code,
            "name": LANG_DISPLAY_NAMES.get(code, code),
        })
    # Sort: named languages first, then by code
    result.sort(key=lambda x: (x["name"] == x["code"], x["name"]))
    return result


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket client connected")

    session = StreamingSession()

    # Notify frontend that models are ready
    await websocket.send_json({
        "type": "status",
        "status": "models_loaded",
        "message": "Whisper + NLLB models are loaded and ready.",
    })

    try:
        while True:
            data = await websocket.receive()

            if "text" in data:
                # Configuration message
                try:
                    payload = json.loads(data["text"])
                    if payload.get("type") == "config":
                        session.webm_stream.clear()
                        session.decoded_sample_count = 0
                        new_target = payload.get("target_lang")
                        if new_target:
                            session.target_lang = new_target
                            logger.info(f"Config updated → target_lang: {session.target_lang}")

                        source_override = payload.get("source_lang")
                        if source_override is not None:
                            session.lang_locker.set_manual_override(source_override)
                            logger.info(f"Config updated → source_lang override: {source_override}")

                except Exception as e:
                    logger.warning(f"Bad config message: {e}")

            elif "bytes" in data:
                # Audio data
                audio_bytes = data["bytes"]
                try:
                    await session.process_audio(audio_bytes, websocket)
                except Exception as e:
                    logger.error(f"Pipeline error (session survived): {e}", exc_info=True)
                    await session._send_error(websocket, f"Processing error: {str(e)}")

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
