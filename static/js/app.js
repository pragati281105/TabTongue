import { AudioCapture } from './audio-capture.js';
import { WebSocketClient } from './ws-client.js';

// --- DOM Elements ---
const actionBtn = document.getElementById('actionBtn');
const targetLangPicker = document.getElementById('targetLangPicker');
const sourceLangPicker = document.getElementById('sourceLangPicker');
const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');
const captionsBox = document.getElementById('captionsBox');
const sourceCaption = document.getElementById('sourceCaption');
const translatedCaption = document.getElementById('translatedCaption');
const interimCaption = document.getElementById('interimCaption');
const langBadge = document.getElementById('langBadge');
const langSearch = document.getElementById('langSearch');

// --- Initialize Modules ---
const capture = new AudioCapture();
const wsClient = new WebSocketClient('/ws');

// Rolling caption history
const captionHistory = [];
const MAX_CAPTIONS = 5;

// --- Populate target language dropdown ---
async function loadLanguages() {
    try {
        const res = await fetch('/api/languages');
        if (!res.ok) return;
        const languages = await res.json();

        // Clear existing options
        targetLangPicker.innerHTML = '';

        // Group: "Popular" vs "All"
        const popular = [
            'eng_Latn', 'fra_Latn', 'deu_Latn', 'hin_Deva', 'spa_Latn',
            'tam_Taml', 'tel_Telu', 'por_Latn', 'ita_Latn', 'jpn_Jpan',
            'kor_Hang', 'zho_Hans', 'arb_Arab', 'rus_Cyrl', 'tur_Latn',
        ];

        const popularGroup = document.createElement('optgroup');
        popularGroup.label = '★ Popular';
        const allGroup = document.createElement('optgroup');
        allGroup.label = 'All Languages';

        for (const lang of languages) {
            const option = document.createElement('option');
            option.value = lang.code;
            option.textContent = lang.name !== lang.code
                ? `${lang.name} (${lang.code})`
                : lang.code;

            if (popular.includes(lang.code)) {
                popularGroup.appendChild(option.cloneNode(true));
            }
            allGroup.appendChild(option);
        }

        targetLangPicker.appendChild(popularGroup);
        targetLangPicker.appendChild(allGroup);

        // Default to English
        targetLangPicker.value = 'eng_Latn';
    } catch (e) {
        console.error('Failed to load languages:', e);
    }
}

// --- Language search/filter ---
if (langSearch) {
    langSearch.addEventListener('input', () => {
        const query = langSearch.value.toLowerCase();
        for (const option of targetLangPicker.options) {
            const text = option.textContent.toLowerCase();
            option.style.display = text.includes(query) ? '' : 'none';
        }
    });
}

// --- WebSocket Message Handling ---
wsClient.connect(
    (response) => {
        switch (response.type) {
            case 'caption':
                handleCaption(response);
                break;
            case 'interim':
                handleInterim(response);
                break;
            case 'lang_detected':
                handleLangDetected(response);
                break;
            case 'status':
                handleStatus(response);
                break;
            default:
                // Legacy fallback for old protocol
                if (response.translated) {
                    handleCaption({
                        source: response.translated,
                        translated: response.translated,
                        is_final: true,
                    });
                }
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

function handleCaption(data) {
    // Clear interim
    if (interimCaption) interimCaption.textContent = '';

    // Update source caption
    if (sourceCaption && data.source) {
        sourceCaption.textContent = `[Original]: ${data.source}`;
        sourceCaption.className = 'caption-source';
    }

    // Update translated caption
    if (translatedCaption && data.translated) {
        // Add to history
        captionHistory.push(data.translated);
        if (captionHistory.length > MAX_CAPTIONS) {
            captionHistory.shift();
        }
        translatedCaption.textContent = captionHistory.join('\n');
        translatedCaption.className = 'caption-translated';
    }

    captionsBox.className = 'captions-wrapper active';
    captionsBox.scrollTop = captionsBox.scrollHeight;
}

function handleInterim(data) {
    if (interimCaption && data.source) {
        interimCaption.textContent = `Listening: ${data.source}...`;
        interimCaption.className = 'caption-interim';
        captionsBox.scrollTop = captionsBox.scrollHeight;
    }
}

function handleLangDetected(data) {
    if (!langBadge) return;

    const lang = data.lang || '?';
    const locked = data.is_locked;
    const confidence = data.confidence || 0;

    langBadge.textContent = locked
        ? `🔒 ${lang.toUpperCase()}`
        : `🔍 ${lang.toUpperCase()} (${Math.round(confidence * 100)}%)`;

    langBadge.className = `lang-badge ${locked ? 'locked' : 'detecting'}`;
}

function handleStatus(data) {
    if (data.status === 'error') {
        console.error('Server error:', data.message);
    } else if (data.status === 'models_loaded') {
        console.log('Models ready:', data.message);
    }
}

// --- Button Action ---
actionBtn.addEventListener('click', async () => {
    if (capture.isActive()) {
        capture.stop();
    } else {
        try {
            updateButtonState(true);
            sendConfig();

            await capture.start(
                (chunk) => {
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

// --- Config updates ---
targetLangPicker.addEventListener('change', () => {
    if (capture.isActive()) {
        sendConfig();
    }
});

if (sourceLangPicker) {
    sourceLangPicker.addEventListener('change', () => {
        if (capture.isActive()) {
            sendConfig();
        }
    });
}

function sendConfig() {
    const config = {
        type: 'config',
        target_lang: targetLangPicker.value,
        source_lang: sourceLangPicker ? sourceLangPicker.value : 'auto',
    };
    console.log('Sending config:', config);
    wsClient.send(JSON.stringify(config));
}

function updateButtonState(isRunning) {
    if (isRunning) {
        actionBtn.textContent = 'Stop Sharing';
        actionBtn.classList.add('btn-stop');
        if (translatedCaption) translatedCaption.textContent = 'Listening for audio...';
        if (translatedCaption) translatedCaption.className = 'caption-translated empty';
        if (sourceCaption) sourceCaption.textContent = '';
        if (interimCaption) interimCaption.textContent = '';
        captionHistory.length = 0;
        captionsBox.className = 'captions-wrapper active';
    } else {
        actionBtn.textContent = 'Share Tab Audio';
        actionBtn.classList.remove('btn-stop');
        if (translatedCaption) translatedCaption.textContent = 'Capture stopped.';
        if (translatedCaption) translatedCaption.className = 'caption-translated empty';
        captionsBox.className = 'captions-wrapper';
    }
}

// --- Load languages on page init ---
loadLanguages();
