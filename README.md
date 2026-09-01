# LiveDub — Local Live Video Translation Tool

A browser-assisted, real-time audio transcription and translation engine running completely on your local machine. LiveDub captures the audio of any browser tab (e.g. a YouTube video in French, Hindi, German, Tamil, Telugu, or any of 200+ languages), transcribes it using streaming incremental decoding, translates it to a selected target language, and renders dual captions (source + translated) in near-real-time. Made with zero cloud API dependencies and zero API keys.

---

## Short Repository Description (For GitHub / Git)
> **LiveDub:** A local, real-time browser tab audio transcription and translation tool powered by whisper_streaming (incremental STT with LocalAgreement + Silero VAD) and NLLB-200 (200+ language translation). No cloud APIs, no keys, 100% private.

---

## Technical Stack & Architecture

- **Frontend:** Plain HTML5/CSS and ES6 Modular Javascript. Tab audio is captured natively using the browser `getDisplayMedia` API and streamed in continuous 500ms chunks via `MediaRecorder`.
- **Backend:** A lightweight Python server built with `FastAPI` and `WebSockets`.
- **AI Engine:**
  - **Speech-To-Text:** `whisper_streaming` (ufal/whisper_streaming) wrapping `faster-whisper` with LocalAgreement policy for stable incremental output, plus Silero VAD for silence detection and utterance segmentation.
  - **Translation:** `NLLB-200` (No Language Left Behind) by Meta, distilled 600M variant, supporting 200+ languages. Translation is sentence-gated for accuracy.
- **Key Features:**
  - Language auto-detection with locking (prevents mid-session flips)
  - Sentence-gated translation (only translates complete sentences)
  - Backpressure handling (drops stale audio if inference falls behind)
  - Dual captions: source transcript + translated text + interim partial words
  - Manual source language override

```
[Browser Tab Audio] → (getDisplayMedia) → [500ms WebM/Opus Blobs]
      |
      v (WebSocket binary)
[FastAPI Server] → [ffmpeg decode] → [VACOnlineASRProcessor]
      |               |                    |
      |               |                    ├── Silero VAD (skip silence)
      |               |                    └── FasterWhisperASR + LocalAgreement
      |               |
      |               v
      |         [LanguageLocker] → [SentenceBuffer] → [NLLB-200]
      |
      v (WebSocket JSON)
[Dual Caption Overlay: source | interim | translated]
```

---

## Setup & Operation

### Prerequisites
- Python 3.10 to 3.13
- Modern web browser (Chrome, Edge, or Opera)
- `ffmpeg` installed and on PATH

### Installation
1. Clone the repository and navigate into the project directory:
   ```bash
   git clone <your-repo-url>
   cd livedub
   ```
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\Activate.ps1
   ```
3. Install required packages:
   ```bash
   pip install fastapi uvicorn faster-whisper transformers torch sentencepiece protobuf
   pip install whisper-streaming librosa soundfile numpy
   ```

### Running the App
1. Start the FastAPI server:
   ```bash
   python server.py
   ```
2. Open `http://localhost:8000` in your web browser.
3. Choose a source language (or leave on Auto-detect) and a target language.
4. Click **"Share Tab Audio"**, select the target browser tab, check **"Share tab audio"**, and click Share.
5. Translated captions will appear on the dashboard in near-real-time, with source text and interim partial words shown alongside.
