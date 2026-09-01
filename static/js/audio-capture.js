/**
 * Module responsible for capturing browser tab audio using standard media APIs.
 * Streams small chunks (500ms) to feed the backend's rolling buffer for
 * incremental transcription.
 */
export class AudioCapture {
    constructor() {
        this.stream = null;
        this.mediaRecorder = null;
        this.onChunkCallback = null;
        this.onStopCallback = null;
    }

    /**
     * Start capturing display media audio.
     * @param {Function} onChunk - Fired every 500ms with a Blob chunk of audio data.
     * @param {Function} onStop - Fired when recording stops.
     */
    async start(onChunk, onStop) {
        this.onChunkCallback = onChunk;
        this.onStopCallback = onStop;

        try {
            // Screen or tab sharing with requested audio
            this.stream = await navigator.mediaDevices.getDisplayMedia({
                video: true,
                audio: true
            });

            // Stop and release the video track immediately as we only want audio
            const videoTracks = this.stream.getVideoTracks();
            videoTracks.forEach(track => track.stop());

            const audioTracks = this.stream.getAudioTracks();
            if (audioTracks.length === 0) {
                this.stop();
                throw new Error("No audio track selected. Make sure to share tab/system audio.");
            }

            // Create media recorder with just the audio tracks
            const audioStream = new MediaStream(audioTracks);

            // Listen to browser-native "Stop share" clicks
            audioTracks[0].addEventListener('ended', () => {
                this.stop();
            });

            // Record using standard Opus format support
            const options = { mimeType: 'audio/webm;codecs=opus' };
            this.mediaRecorder = new MediaRecorder(audioStream, options);

            this.mediaRecorder.ondataavailable = (event) => {
                if (event.data && event.data.size > 0 && this.onChunkCallback) {
                    this.onChunkCallback(event.data);
                }
            };

            // Capture chunks every 400ms for low-latency real-time streaming
            this.mediaRecorder.start(400);
        } catch (err) {
            this.stop();
            throw err;
        }
    }

    /**
     * Stop capturing and clean up all media resources.
     */
    stop() {
        if (this.mediaRecorder && this.mediaRecorder.state !== 'inactive') {
            this.mediaRecorder.stop();
        }
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
        }
        this.mediaRecorder = null;
        this.stream = null;

        if (this.onStopCallback) {
            this.onStopCallback();
            this.onStopCallback = null;
        }
    }

    /**
     * Checks if the capture is currently active.
     */
    isActive() {
        return !!this.stream;
    }
}
