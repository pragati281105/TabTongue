import { AudioCapture } from './audio-capture.js';
import { WebSocketClient } from './ws-client.js';

const actionBtn = document.getElementById('actionBtn');
const langPicker = document.getElementById('langPicker');
const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');
const captionText = document.getElementById('captionText');
const captionsBox = document.getElementById('captionsBox');

// Initialize modules
const capture = new AudioCapture();
const wsClient = new WebSocketClient('/ws');

// Connect WebSocket for infrastructure test
wsClient.connect(
    (response) => {
        // UI updates when WS sends status message back (for Phase 1 verification)
        if (response.translated) {
            captionText.textContent = response.translated;
            captionText.className = 'caption-text';
            captionsBox.className = 'captions-wrapper active';
        }
    },
    (status) => {
        if (status === 'connected') {
            statusDot.className = 'status-dot connected';
            statusText.textContent = 'Server Connected';
        } else {
            statusDot.className = 'status-dot disconnected';
            statusText.textContent = 'Server Disconnected';
            captionsBox.className = 'captions-wrapper';
        }
    }
);

actionBtn.addEventListener('click', async () => {
    if (capture.isActive()) {
        capture.stop();
    } else {
        try {
            updateButtonState(true);
            
            // Send initial translation config
            sendTranslationConfig();

            await capture.start(
                (chunk) => {
                    console.log(`[Phase 3 Audio] Captured chunk: ${chunk.size} bytes. Transmitting to server.`);
                    wsClient.send(chunk);
                },
                () => {
                    updateButtonState(false);
                }
            );
        } catch (err) {
            console.error("Audio capture failed:", err);
            alert(`Could not start sharing: ${err.message}`);
            updateButtonState(false);
        }
    }
});

// Update translation target language state on change
langPicker.addEventListener('change', () => {
    if (capture.isActive()) {
        sendTranslationConfig();
    }
});

function sendTranslationConfig() {
    const configMsg = JSON.stringify({
        type: 'config',
        target_lang: langPicker.value
    });
    console.log(`Sending config: ${configMsg}`);
    wsClient.send(configMsg);
}

function updateButtonState(isRunning) {
    if (isRunning) {
        actionBtn.textContent = 'Stop Sharing';
        actionBtn.classList.add('btn-stop');
        captionText.textContent = 'Capturing tab audio... Chunk sizes logged in DevTools.';
        captionText.className = 'caption-text empty';
        captionsBox.className = 'captions-wrapper active';
    } else {
        actionBtn.textContent = 'Share Tab Audio';
        actionBtn.classList.remove('btn-stop');
        captionText.textContent = 'Capture stopped. Ready to share again.';
        captionText.className = 'caption-text empty';
        captionsBox.className = 'captions-wrapper';
    }
}
