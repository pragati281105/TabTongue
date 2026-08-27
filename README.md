# LiveDub — Local Live Video Translation Tool

A browser-assisted, real-time audio transcription and translation engine running completely on your local machine. LiveDub captures the audio of any browser tab (e.g. a YouTube video in French, Hindi, German, Tamil, Telugu, or English), transcribes it, translates it to a selected target language, and renders the translations as near-real-time captions. Made with zero cloud API dependencies and zero API keys.

---

## Short Repository Description (For GitHub / Git)
> **LiveDub:** A local, real-time browser tab audio transcription and translation tool powered by faster-whisper (STT) and NLLB-200 (Translation). No cloud APIs, no keys, 100% private.

---

## Technical Stack & Architecture

- **Frontend:** Plain HTML5/CSS and ES6 Modular Javascript. Tab audio is captured natively using the browser `getDisplayMedia` API and chunked utilizing `MediaRecorder`.
- **Backend:** A lightweight Python server built with `FastAPI` and `WebSockets`. 
- **AI Engine:**
  - **Speech-To-Text:** `faster-whisper` (utilizing CTranslate2 for ultra-fast, low-memory transcription on CPU or GPU).
  - **Translation:** `NLLB-200` (No Language Left Behind) by Meta, distilled 600M variant for versatile, multi-lingual translations.

```
[Browser Tab Audio] -> (getDisplayMedia) -> [Chunked Blobs (5s)]
      |
      v (WebSocket)
[FastAPI Server] -> [faster-whisper (STT)] -> [NLLB-200 (Translation)] -> [JSON response]
      |
      v (WebSocket)
[HTML Caption Box Overlay]
```

---

## Setup & Operation

### Prerequisites
- Python 3.10 to 3.13
- Modern web browser (Chrome, Edge, or Opera)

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
   pip install fastapi uvicorn faster-whisper transformers torch
   ```

### Running the App
1. Start the FastAPI server:
   ```bash
   python server.py
   ```
2. Open `http://localhost:8000` in your web browser.
3. Choose a target language from the dropdown menu.
4. Click **"Share Tab Audio"**, select the target browser tab, check **"Share tab audio"**, and click Share.
5. Translated subtitles will appear on the dashboard in near-real-time.
