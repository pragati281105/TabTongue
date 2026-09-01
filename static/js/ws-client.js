/**
 * Module responsible for WebSocket client connection lifecycle.
 */
export class WebSocketClient {
    constructor(urlPath) {
        this.urlPath = urlPath;
        this.socket = null;
        this.onMessageCallback = null;
        this.onStatusChangeCallback = null;
    }

    /**
     * Connect to the websocket server.
     */
    connect(onMessage, onStatusChange) {
        this.onMessageCallback = onMessage;
        this.onStatusChangeCallback = onStatusChange;

        const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const fullUrl = `${proto}//${window.location.host}${this.urlPath}`;
        
        this.socket = new WebSocket(fullUrl);

        this.socket.onopen = () => {
            console.log("WebSocket connected successfully to:", fullUrl);
            this.notifyStatus('connected');
        };

        this.socket.onmessage = (event) => {
            if (this.onMessageCallback) {
                try {
                    const data = JSON.parse(event.data);
                    this.onMessageCallback(data);
                } catch (e) {
                    console.error("WebSocket message parsing error:", e);
                }
            }
        };

        this.socket.onclose = (event) => {
            console.warn("WebSocket closed (code:", event.code, "reason:", event.reason, "). Reconnecting in 3s...");
            this.notifyStatus('disconnected');
            // Reconnect sequence
            setTimeout(() => this.connect(onMessage, onStatusChange), 3000);
        };

        this.socket.onerror = (err) => {
            console.error("WebSocket transport error:", err);
        };
    }

    notifyStatus(status) {
        if (this.onStatusChangeCallback) {
            this.onStatusChangeCallback(status);
        }
    }

    /**
     * Send raw data (string or bytes) across the WebSocket.
     */
    send(data) {
        if (this.socket && this.socket.readyState === WebSocket.OPEN) {
            this.socket.send(data);
        }
    }
}
