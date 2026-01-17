/**
 * AI Voice Assistant - Frontend
 * Optimized WebSocket handling with improved state management
 */

class AudioPlayer {
    constructor() {
        this.context = null;
        this.queue = [];
        this.isPlaying = false;
        this.sampleRate = 24000;
    }

    setSampleRate(rate) {
        this.sampleRate = rate;
    }

    ensureContext() {
        if (!this.context || this.context.state === 'closed') {
            this.context = new (window.AudioContext || window.webkitAudioContext)({
                sampleRate: this.sampleRate
            });
        }
        if (this.context.state === 'suspended') {
            this.context.resume();
        }
    }

    async enqueue(arrayBuffer) {
        this.queue.push(arrayBuffer);
        if (!this.isPlaying) {
            await this.playNext();
        }
    }

    async playNext() {
        if (this.queue.length === 0) {
            this.isPlaying = false;
            return;
        }

        this.isPlaying = true;
        this.ensureContext();

        const buffer = this.queue.shift();

        try {
            const pcm16 = new Int16Array(buffer);
            const float32 = new Float32Array(pcm16.length);
            
            for (let i = 0; i < pcm16.length; i++) {
                float32[i] = pcm16[i] / 32768.0;
            }

            const audioBuffer = this.context.createBuffer(1, float32.length, this.sampleRate);
            audioBuffer.getChannelData(0).set(float32);

            const source = this.context.createBufferSource();
            source.buffer = audioBuffer;
            source.connect(this.context.destination);
            source.onended = () => this.playNext();
            source.start();
        } catch (e) {
            console.error('Playback error:', e);
            this.playNext();
        }
    }

    clear() {
        this.queue = [];
        this.isPlaying = false;
    }
}


class AudioRecorder {
    constructor(onData) {
        this.onData = onData;
        this.context = null;
        this.stream = null;
        this.processor = null;
        this.source = null;
        this.isRecording = false;
    }

    async start() {
        if (this.isRecording) return;

        try {
            this.stream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    channelCount: 1,
                    sampleRate: 16000,
                    echoCancellation: true,
                    noiseSuppression: true,
                    autoGainControl: true,
                }
            });

            this.context = new (window.AudioContext || window.webkitAudioContext)({
                sampleRate: 16000
            });

            this.source = this.context.createMediaStreamSource(this.stream);
            this.processor = this.context.createScriptProcessor(4096, 1, 1);

            this.processor.onaudioprocess = (e) => {
                if (!this.isRecording) return;
                const float32 = e.inputBuffer.getChannelData(0);
                const pcm16 = this.float32ToPCM16(float32);
                this.onData(pcm16.buffer);
            };

            this.source.connect(this.processor);
            this.processor.connect(this.context.destination);
            this.isRecording = true;

            return true;
        } catch (e) {
            console.error('Recording error:', e);
            return false;
        }
    }

    stop() {
        this.isRecording = false;

        if (this.processor) {
            this.processor.disconnect();
            this.processor = null;
        }
        if (this.source) {
            this.source.disconnect();
            this.source = null;
        }
        if (this.context) {
            this.context.close();
            this.context = null;
        }
        if (this.stream) {
            this.stream.getTracks().forEach(t => t.stop());
            this.stream = null;
        }
    }

    float32ToPCM16(float32) {
        const pcm16 = new Int16Array(float32.length);
        for (let i = 0; i < float32.length; i++) {
            const s = Math.max(-1, Math.min(1, float32[i]));
            pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
        }
        return pcm16;
    }
}


class ChatApp {
    constructor() {
        // DOM Elements
        this.elements = {
            chat: document.getElementById('chat'),
            input: document.getElementById('input'),
            sendBtn: document.getElementById('send'),
            micBtn: document.getElementById('mic-btn'),
            statusIndicator: document.getElementById('status-indicator'),
            statusText: document.getElementById('status-text'),
            sources: document.getElementById('sources'),
            transcriptPreview: document.getElementById('transcript-preview'),
            liveTranscript: document.getElementById('live-transcript'),
            recordingIndicator: document.getElementById('recording-indicator'),
        };

        // State
        this.ws = null;
        this.currentMessage = null;
        this.reconnectAttempts = 0;
        this.maxReconnectAttempts = 5;

        // Audio
        this.player = new AudioPlayer();
        this.recorder = new AudioRecorder((data) => this.sendAudioData(data));

        // Initialize
        this.init();
    }

    init() {
        this.connect();
        this.setupEventListeners();
        this.autoResizeTextarea();
    }

    // =========================================================================
    // WebSocket
    // =========================================================================

    connect() {
        this.setStatus('connecting', 'Connecting...');

        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const url = `${protocol}//${window.location.host}/ws/chat`;

        this.ws = new WebSocket(url);
        this.ws.binaryType = 'arraybuffer';

        this.ws.onopen = () => {
            this.setStatus('connected', 'Connected');
            this.reconnectAttempts = 0;
        };

        this.ws.onclose = () => {
            this.setStatus('disconnected', 'Disconnected');
            this.scheduleReconnect();
        };

        this.ws.onerror = () => {
            this.setStatus('disconnected', 'Connection Error');
        };

        this.ws.onmessage = (e) => this.handleMessage(e);
    }

    scheduleReconnect() {
        if (this.reconnectAttempts >= this.maxReconnectAttempts) {
            this.setStatus('disconnected', 'Connection Failed');
            return;
        }

        const delay = Math.min(1000 * Math.pow(2, this.reconnectAttempts), 30000);
        this.reconnectAttempts++;

        setTimeout(() => this.connect(), delay);
    }

    setStatus(type, text) {
        this.elements.statusIndicator.className = `status-indicator ${type}`;
        this.elements.statusText.textContent = text;
    }

    send(data) {
        if (this.ws?.readyState === WebSocket.OPEN) {
            this.ws.send(typeof data === 'string' ? data : JSON.stringify(data));
        }
    }

    sendAudioData(buffer) {
        if (this.ws?.readyState === WebSocket.OPEN) {
            this.ws.send(buffer);
        }
    }

    // =========================================================================
    // Message Handling
    // =========================================================================

    handleMessage(event) {
        if (event.data instanceof ArrayBuffer) {
            this.player.enqueue(event.data);
            return;
        }

        try {
            const msg = JSON.parse(event.data);

            switch (msg.type) {
                case 'assistant_audio_format':
                    const match = msg.mime_type?.match(/rate=(\d+)/);
                    if (match) this.player.setSampleRate(parseInt(match[1]));
                    break;

                case 'assistant_start':
                    this.removeWelcome();
                    this.currentMessage = this.addMessage('assistant', '');
                    this.currentMessage.classList.add('speaking');
                    break;

                case 'assistant_delta':
                    if (this.currentMessage) {
                        const textEl = this.currentMessage.querySelector('.message-text');
                        textEl.textContent += msg.delta;
                        this.scrollToBottom();
                    }
                    break;

                case 'assistant_done':
                    if (this.currentMessage) {
                        this.currentMessage.classList.remove('speaking');
                        const textEl = this.currentMessage.querySelector('.message-text');
                        if (msg.text) textEl.textContent = msg.text;
                    }
                    this.currentMessage = null;
                    this.renderSources(msg.sources || []);
                    break;

                case 'user_transcript':
                    if (msg.text?.trim()) {
                        this.removeWelcome();
                        this.addMessage('user', msg.text);
                        this.elements.liveTranscript.textContent = msg.text;
                    }
                    break;

                case 'error':
                    this.addMessage('error', `Error: ${msg.message}`);
                    break;
            }
        } catch (e) {
            console.error('Parse error:', e);
        }
    }

    // =========================================================================
    // UI Helpers
    // =========================================================================

    removeWelcome() {
        const welcome = this.elements.chat.querySelector('.welcome-card');
        if (welcome) welcome.remove();
    }

    addMessage(role, text) {
        const msg = document.createElement('div');
        msg.className = `message ${role}`;

        const avatar = document.createElement('div');
        avatar.className = 'message-avatar';
        avatar.innerHTML = role === 'assistant' 
            ? '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/></svg>'
            : '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>';

        const content = document.createElement('div');
        content.className = 'message-content';

        const textEl = document.createElement('div');
        textEl.className = 'message-text';
        textEl.textContent = text;

        content.appendChild(textEl);
        msg.appendChild(avatar);
        msg.appendChild(content);

        this.elements.chat.appendChild(msg);
        this.scrollToBottom();

        return msg;
    }

    scrollToBottom() {
        this.elements.chat.scrollTop = this.elements.chat.scrollHeight;
    }

    renderSources(sources) {
        if (!sources.length) {
            this.elements.sources.innerHTML = `
                <div class="empty-sources">
                    <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" opacity="0.5">
                        <circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/>
                    </svg>
                    <p>No sources found for this query</p>
                </div>`;
            return;
        }

        this.elements.sources.innerHTML = sources.map((s, i) => `
            <div class="source-card">
                <div class="source-header">
                    <span class="source-id">Source ${i + 1}</span>
                    ${s.score ? `<span class="source-score">Score: ${s.score}</span>` : ''}
                </div>
                <div class="source-preview">${this.escapeHtml(s.text_preview || '')}</div>
                ${Object.keys(s.properties || {}).length ? `
                    <div class="source-meta">
                        ${Object.entries(s.properties).map(([k, v]) => `${k}: ${v}`).join(' • ')}
                    </div>
                ` : ''}
            </div>
        `).join('');
    }

    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    // =========================================================================
    // Event Listeners
    // =========================================================================

    setupEventListeners() {
        // Send button
        this.elements.sendBtn.addEventListener('click', () => this.sendText());

        // Enter key
        this.elements.input.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.sendText();
            }
        });

        // Spacebar for voice (when not focused on input)
        document.addEventListener('keydown', (e) => {
            if (e.code === 'Space' && document.activeElement !== this.elements.input) {
                e.preventDefault();
                this.startRecording();
            }
        });

        document.addEventListener('keyup', (e) => {
            if (e.code === 'Space' && document.activeElement !== this.elements.input) {
                this.stopRecording();
            }
        });

        // Mic button - mouse
        this.elements.micBtn.addEventListener('mousedown', (e) => {
            e.preventDefault();
            this.startRecording();
        });
        this.elements.micBtn.addEventListener('mouseup', () => this.stopRecording());
        this.elements.micBtn.addEventListener('mouseleave', () => {
            if (this.recorder.isRecording) this.stopRecording();
        });

        // Mic button - touch
        this.elements.micBtn.addEventListener('touchstart', (e) => {
            e.preventDefault();
            this.startRecording();
        });
        this.elements.micBtn.addEventListener('touchend', (e) => {
            e.preventDefault();
            this.stopRecording();
        });
        this.elements.micBtn.addEventListener('touchcancel', () => this.stopRecording());
    }

    autoResizeTextarea() {
        const textarea = this.elements.input;
        textarea.addEventListener('input', () => {
            textarea.style.height = 'auto';
            textarea.style.height = Math.min(textarea.scrollHeight, 150) + 'px';
        });
    }

    // =========================================================================
    // Actions
    // =========================================================================

    sendText() {
        const text = this.elements.input.value.trim();
        if (!text || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;

        this.removeWelcome();
        this.addMessage('user', text);
        this.send({ type: 'user_message', text });
        this.elements.input.value = '';
        this.elements.input.style.height = 'auto';

        // Ensure audio context is ready
        this.player.ensureContext();
    }

    async startRecording() {
        if (this.recorder.isRecording) return;

        this.player.ensureContext();
        
        const started = await this.recorder.start();
        if (!started) {
            alert('Could not access microphone. Please check permissions.');
            return;
        }

        this.send({ type: 'audio_start', sample_rate_hz: 16000 });
        this.elements.micBtn.classList.add('recording');
        this.elements.recordingIndicator.classList.remove('hidden');
        this.elements.transcriptPreview.classList.remove('hidden');
        this.elements.liveTranscript.textContent = '';
    }

    stopRecording() {
        if (!this.recorder.isRecording) return;

        this.recorder.stop();
        this.send({ type: 'audio_end' });
        this.elements.micBtn.classList.remove('recording');
        this.elements.recordingIndicator.classList.add('hidden');
    }
}

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    window.app = new ChatApp();
});
