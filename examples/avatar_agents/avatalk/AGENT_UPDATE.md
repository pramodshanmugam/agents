# Python Agent Update Summary

## Changes Made

Updated `agent_worker.py` to work with the new direct LiveKit integration architecture.

### Key Changes

1. **Removed**: `AvatarSession` from livekit-plugins-avatalk
2. **Added**: `AvatalkWebSocketClient` class for direct WebSocket communication
3. **Simplified**: Agent now only sends audio to Go gateway via WebSocket
4. **Architecture**: Go gateway handles LiveKit connection and publishes video/audio tracks

### New Flow

```
Python Agent → WebSocket (audio) → Go Gateway → LiveKit Room
                                         ↓              ↑
                                   Triton Inference   Audio/Video Tracks
```

## How to Test

### 1. Ensure Go Gateway is Running

```bash
# Should already be running in your terminal
# If not, start it:
cd /home/ubuntu/avatalk/new-gateway
./bin/gateway
```

Expected log: `Session initialization with room parameter required`

### 2. Start Python Agent

```bash
cd /home/ubuntu/avatalk/agents/examples/avatar_agents/avatalk
source venv/bin/activate
python agent_worker.py dev
```

### 3. Connect to LiveKit Room

Open your LiveKit test client or web app and join a room. The Python agent will:
1. Join the LiveKit room
2. Connect to Go gateway via WebSocket with room name
3. Send audio to Go gateway when TTS generates speech
4. Go gateway generates video and publishes to LiveKit

### Expected Logs

**Python Agent:**
```
Connecting to Go gateway: ws://localhost:8090/ws?room=<room-name>&session_id=<job-id>
Connected to Go gateway WebSocket
Received ConnectAck: {'type': 'ConnectAck', 'session_id': '...'}
Sent 12345 bytes of audio to Go gateway
```

**Go Gateway:**
```
Session <id>: Initializing LiveKit connection
Session <id>: Connected to LiveKit room '<room-name>' as 'avatalk-gateway-<id>'
Session <id>: Published video (256x256@16fps) and audio (16kHz) tracks
Session <id>: Starting render loop at 16 FPS
Session <id>: Processing audio chunk 0 (1000 samples, final=false)
Session <id>: Queued frame 0 (timestamp: 0s)
Session <id>: Sent audio chunk 0 (timestamp: 0s)
Session <id>: Video playback started (synced with audio)
Session <id>: Sent frame 0 to LiveKit (timestamp: 0s)
```

## Troubleshooting

### WebSocket Connection Failed
- Check Go gateway is running on port 8090
- Verify `AVATALK_WS_URL` in `.env` is set to `ws://localhost:8090/ws`

### No Video in LiveKit
- Check Go gateway logs for "Published video track"
- Verify room name matches between Python agent and Go gateway
- Check LiveKit credentials in Go gateway `.env`

### Audio-Video Sync Issues
- Check Go gateway logs for frame timestamps (should be 62.5ms intervals)
- Verify "Video playback started (synced with audio)" message appears
- Check for drift correction messages

## Code Changes Summary

### Before (Old Architecture)
```python
from livekit.plugins.avatalk.avatar import AvatarSession

avatar = AvatarSession()
await avatar.start(session, room=ctx.room)
# Avatar session handled WebSocket and LiveKit
```

### After (New Architecture)
```python
avatalk_client = AvatalkWebSocketClient(
    url=avatalk_ws_url,
    room_name=ctx.room.name,
    session_id=ctx.job.id
)
await avatalk_client.connect()
# Only sends audio to Go gateway
# Go gateway handles LiveKit directly
```

## Benefits

1. **Simpler Python Code**: No avatar session management
2. **Better Sync**: Go gateway controls frame pacing and A/V sync
3. **Lower Latency**: Direct LiveKit connection from Go
4. **Easier Debugging**: Clear separation of concerns
