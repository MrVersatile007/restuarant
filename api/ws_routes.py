import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query
from fastapi.responses import HTMLResponse

from pipeline.session import session_manager
from pipeline.orchestrator import orchestrator
from pipeline.streaming import StreamingConversationHandler

logger = logging.getLogger(__name__)

ws_router = APIRouter()


@ws_router.websocket("/ws/conversation/{session_id}")
async def websocket_conversation(
    websocket: WebSocket,
    session_id: str,
):
    """
    WebSocket endpoint for live streaming conversation.

    Connect after creating a session via POST /api/v1/session/start.

    Send:
      - Binary frames: raw 16kHz 16-bit PCM audio chunks
      - Text frames: JSON {"type": "text", "text": "your message"}

    Receive:
      - {"type": "status", "status": "listening|transcribing|thinking|speaking"}
      - {"type": "vad_speech_start"}
      - {"type": "vad_speech_end"}
      - {"type": "transcript", "text": "..."}
      - {"type": "response_text", "text": "..."}
      - {"type": "response_audio", "audio": "<base64>", "format": "wav"}
      - {"type": "order_finalized", "order": {...}}
      - {"type": "error", "message": "..."}
    """
    # Validate session exists
    session = session_manager.get_session(session_id)
    if session is None:
        await websocket.close(code=4004, reason="Session not found or expired")
        return

    await websocket.accept()
    logger.info(f"WebSocket connected: {session_id}")

    # Send greeting audio on connect
    try:
        greeting = orchestrator.get_greeting(session.restaurant_id)
        tts_result = await orchestrator.tts.synthesize(text=greeting)
        import base64, json
        await websocket.send_text(json.dumps({
            "type": "greeting",
            "text": greeting,
            "audio": base64.b64encode(tts_result.audio_bytes).decode("utf-8"),
            "format": tts_result.format,
        }))
    except Exception as e:
        logger.error(f"Failed to send greeting: {e}")

    # Start streaming handler
    handler = StreamingConversationHandler(
        websocket=websocket,
        session_id=session_id,
    )
    await handler.run()

    logger.info(f"WebSocket closed: {session_id}")


@ws_router.get("/ws/test", response_class=HTMLResponse)
async def websocket_test_page():
    """
    Browser-based WebSocket test client.
    Visit http://localhost:8000/api/v1/ws/test in your browser.
    """
    html = """
<!DOCTYPE html>
<html>
<head>
    <title>Restaurant AI — Live Test</title>
    <style>
        body { font-family: monospace; max-width: 800px; margin: 40px auto; padding: 20px; background: #1a1a1a; color: #00ff00; }
        button { background: #333; color: #00ff00; border: 1px solid #00ff00; padding: 8px 16px; cursor: pointer; margin: 4px; }
        button:hover { background: #00ff00; color: #000; }
        #log { height: 400px; overflow-y: auto; border: 1px solid #333; padding: 10px; margin: 10px 0; }
        input { background: #333; color: #00ff00; border: 1px solid #555; padding: 8px; width: 400px; }
        .msg-status { color: #888; }
        .msg-transcript { color: #ffff00; }
        .msg-response { color: #00ff00; }
        .msg-order { color: #00ffff; }
        .msg-error { color: #ff4444; }
        .msg-vad { color: #ff8800; }
    </style>
</head>
<body>
    <h2>🍽️ Restaurant AI — Live WebSocket Test</h2>

    <div>
        <input id="restaurantId" value="demo_restaurant" placeholder="Restaurant ID" />
        <button onclick="startSession()">Start Session</button>
    </div>
    <br>
    <div>
        <input id="textInput" placeholder="Type a message..." onkeypress="if(event.key==='Enter') sendText()" />
        <button onclick="sendText()">Send Text</button>
    </div>
    <br>
    <div>
        <button onclick="startRecording()">🎤 Start Recording</button>
        <button onclick="stopRecording()">⏹ Stop Recording</button>
        <span id="recordingStatus"></span>
    </div>

    <div id="log"></div>

    <audio id="audioPlayer" autoplay></audio>

<script>
    let ws = null;
    let sessionId = null;
    let audioContext = null;
    let currentAudioSource = null;    // track playing audio for barge-in
    let isAgentSpeaking = false;

    function log(msg, cls='') {
        const div = document.getElementById('log');
        const line = document.createElement('div');
        line.className = 'msg-' + cls;
        line.textContent = new Date().toLocaleTimeString() + ' | ' + msg;
        div.appendChild(line);
        div.scrollTop = div.scrollHeight;
    }

    async function startSession() {
        const restaurantId = document.getElementById('restaurantId').value;
        const resp = await fetch('/api/v1/session/start', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({restaurant_id: restaurantId})
        });
        const data = await resp.json();
        sessionId = data.session_id;
        log('Session started: ' + sessionId, 'status');
        log('Greeting: ' + data.greeting, 'response');
        connectWebSocket();
    }

    function connectWebSocket() {
        const wsUrl = 'ws://' + location.host + '/api/v1/ws/conversation/' + sessionId;
        ws = new WebSocket(wsUrl);
        ws.binaryType = 'arraybuffer';

        ws.onopen = () => log('WebSocket connected', 'status');
        ws.onclose = () => log('WebSocket disconnected', 'status');
        ws.onerror = (e) => log('WebSocket error: ' + e, 'error');

        ws.onmessage = (event) => {
            const msg = JSON.parse(event.data);

            if (msg.type === 'status') {
                log('Status: ' + msg.status, 'status');
            } else if (msg.type === 'greeting') {
                log('Sofia: ' + msg.text, 'response');
                playAudio(msg.audio, msg.format);
            } else if (msg.type === 'vad_speech_start') {
                log('🎤 Speech detected...', 'vad');
                // ── BARGE-IN: stop agent audio immediately ──
                if (isAgentSpeaking) {
                    stopAgentAudio();
                    log('⚡ Barge-in — agent interrupted', 'vad');
                }
            } else if (msg.type === 'vad_speech_end') {
                log('🔇 Speech ended — transcribing...', 'vad');
            } else if (msg.type === 'transcript') {
                log('You said: ' + msg.text, 'transcript');
            } else if (msg.type === 'response_text') {
                log('Sofia: ' + msg.text, 'response');
            } else if (msg.type === 'response_audio') {
                playAudio(msg.audio, msg.format);
            } else if (msg.type === 'order_finalized') {
                log('ORDER FINALIZED: ' + JSON.stringify(msg.order, null, 2), 'order');
            } else if (msg.type === 'error') {
                log('Error: ' + msg.message, 'error');
            }
        };
    }

    function stopAgentAudio() {
        if (currentAudioSource) {
            try {
                currentAudioSource.stop();
            } catch(e) {}
            currentAudioSource = null;
        }
        isAgentSpeaking = false;
    }

    function playAudio(base64Audio, format) {
        // Stop any currently playing audio first
        stopAgentAudio();

        const binary = atob(base64Audio);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);

        if (!audioContext || audioContext.state === 'closed') {
            audioContext = new AudioContext();
        }

        audioContext.decodeAudioData(bytes.buffer, (buffer) => {
            const source = audioContext.createBufferSource();
            source.buffer = buffer;
            source.connect(audioContext.destination);
            source.onended = () => { isAgentSpeaking = false; };
            currentAudioSource = source;
            isAgentSpeaking = true;
            source.start(0);
        });
    }

    function sendText() {
        const text = document.getElementById('textInput').value.trim();
        if (!text || !ws) return;
        ws.send(JSON.stringify({type: 'text', text: text}));
        log('You: ' + text, 'transcript');
        document.getElementById('textInput').value = '';
    }

    async function startRecording() {
        if (!ws) { alert('Start a session first'); return; }

        if (!audioContext || audioContext.state === 'closed') {
            audioContext = new AudioContext({ sampleRate: 16000 });
        }

        const stream = await navigator.mediaDevices.getUserMedia({
            audio: { sampleRate: 16000, channelCount: 1, echoCancellation: true, noiseSuppression: true }
        });

        const source = audioContext.createMediaStreamSource(stream);
        const processor = audioContext.createScriptProcessor(512, 1, 1);

        processor.onaudioprocess = (e) => {
            // Don't send audio while agent is speaking (reduces echo)
            if (isAgentSpeaking) return;
            const float32 = e.inputBuffer.getChannelData(0);
            const int16 = new Int16Array(float32.length);
            for (let i = 0; i < float32.length; i++) {
                int16[i] = Math.max(-32768, Math.min(32767, float32[i] * 32768));
            }
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(int16.buffer);
            }
        };

        source.connect(processor);
        processor.connect(audioContext.destination);
        document.getElementById('recordingStatus').textContent = '🔴 Recording...';
        log('Recording started — speak naturally', 'status');
    }

    function stopRecording() {
        if (audioContext) {
            audioContext.close();
            audioContext = null;
        }
        document.getElementById('recordingStatus').textContent = '';
        log('Recording stopped', 'status');
    }
</script>
</body>
</html>
    """
    return HTMLResponse(content=html)