import logging
import asyncio
import os
import aiohttp
import base64
import json

from dotenv import load_dotenv

from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, WorkerType, cli
from livekit import rtc
from livekit.agents.voice.room_io import RoomOutputOptions
from livekit.plugins import deepgram, openai, silero
from openai import AsyncOpenAI


logger = logging.getLogger("avatalk-avatar-example")
logger.setLevel(logging.INFO)

load_dotenv()


class AvatalkWebSocketClient:
    """Direct WebSocket client for sending audio to Go gateway"""
    
    def __init__(self, url: str, room_name: str, session_id: str):
        self.url = url
        self.room_name = room_name
        self.session_id = session_id
        self.ws: aiohttp.ClientWebSocketResponse | None = None
        self.session: aiohttp.ClientSession | None = None
        self._read_task: asyncio.Task | None = None
        
    async def connect(self):
        """Connect to Go gateway WebSocket"""
        self.session = aiohttp.ClientSession()
        # Add room parameter to WebSocket URL
        ws_url = f"{self.url}?room={self.room_name}&session_id={self.session_id}"
        logger.info(f"Connecting to Go gateway: {ws_url}")
        self.ws = await self.session.ws_connect(ws_url)
        logger.info("Connected to Go gateway WebSocket")
        
        # Wait for ConnectAck
        async for msg in self.ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                data = json.loads(msg.data)
                if data.get("type") == "ConnectAck":
                    logger.info(f"Received ConnectAck: {data}")
                    break
        
        # Start background task to read messages (prevents write buffer from filling)
        self._read_task = asyncio.create_task(self._read_messages())
    
    async def _read_messages(self):
        """Background task to continuously read messages from WebSocket"""
        try:
            async for msg in self.ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    # Log received messages for debugging (without full content to avoid spam)
                    data = json.loads(msg.data)
                    msg_type = data.get("type", "unknown")
                    # Only log message type, not content (AudioData contains large base64 images)
                    if msg_type not in ["AudioData", "Frame"]:
                        logger.debug(f"Received {msg_type} from Go gateway")
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    logger.error(f"WebSocket error: {self.ws.exception()}")
                    break
        except Exception as e:
            logger.error(f"Error reading WebSocket messages: {e}")
    
    async def send_wav_segment(self, wav_bytes: bytes, sample_rate: int, num_channels: int):
        """Send WAV audio segment to Go gateway"""
        # Reconnect if WebSocket is closed or not connected
        if not self.ws or self.ws.closed:
            logger.info("WebSocket closed, reconnecting...")
            await self.close()  # Clean up old connection
            await self.connect()  # Reconnect
            
        if not self.ws:
            logger.error("WebSocket not connected")
            return
            
        # Send UploadWavStart
        start_msg = {
            "type": "UploadWavStart",
            "sample_rate": sample_rate,
            "channels": num_channels,
            "total_bytes": len(wav_bytes)
        }
        await self.ws.send_str(json.dumps(start_msg))
        
        # Send WAV data in chunks
        chunk_size = 128 * 1024  # 128KB chunks
        for i in range(0, len(wav_bytes), chunk_size):
            chunk = wav_bytes[i:i + chunk_size]
            chunk_msg = {
                "type": "UploadWavChunk",
                "chunk_b64": base64.b64encode(chunk).decode("ascii")
            }
            await self.ws.send_str(json.dumps(chunk_msg))
        
        # Send UploadWavEnd
        end_msg = {"type": "UploadWavEnd"}
        await self.ws.send_str(json.dumps(end_msg))
        logger.info(f"Sent {len(wav_bytes)} bytes of audio to Go gateway")

    async def send_cancel(self):
        """Send Cancel message to Go gateway to flush queues"""
        if self.ws and not self.ws.closed:
            msg = {"type": "Cancel"}
            await self.ws.send_str(json.dumps(msg))
            logger.info("Sent Cancel to Go gateway")
    
    async def close(self):
        """Close WebSocket connection"""
        if self._read_task:
            self._read_task.cancel()
            try:
                await self._read_task
            except asyncio.CancelledError:
                pass
        if self.ws:
            await self.ws.close()
        if self.session:
            await self.session.close()


async def entrypoint(ctx: JobContext):
    await ctx.connect()
    
    # Get API keys for direct usage
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set")
    
    deepgram_api_key = os.getenv("DEEPGRAM_API_KEY")
    if not deepgram_api_key:
        raise ValueError("DEEPGRAM_API_KEY is not set")
    
    # Create plugin instances with direct API keys
    custom_stt = deepgram.STT(api_key=deepgram_api_key)
    custom_llm = openai.LLM(api_key=openai_api_key)
    
    # Direct OpenAI Client for lower latency TTS
    aclient = AsyncOpenAI(api_key=openai_api_key)
    
    # Use OpenAI TTS (most stable option)
    custom_tts = openai.TTS(
        api_key=openai_api_key,
        voice="alloy",  # Options: alloy, echo, fable, onyx, nova, shimmer
    )
    
    session = AgentSession(
        # Speech-to-text (STT) - using direct Deepgram API
        stt=custom_stt,
        # Large Language Model (LLM) - using direct OpenAI API
        llm=custom_llm,
        # Text-to-speech (TTS) - using ElevenLabs
        tts=custom_tts,
        
        # VAD and turn detection
        vad=silero.VAD.load(),
        preemptive_generation=False,
        resume_false_interruption=False,
        false_interruption_timeout=1.0,
    )

    avatalk_ws_url = os.getenv("AVATALK_WS_URL", "ws://localhost:8090/ws")
    
    # Connect to Go gateway WebSocket
    # Go gateway will join LiveKit room directly and publish video/audio tracks
    avatalk_client = AvatalkWebSocketClient(
        url=avatalk_ws_url,
        room_name=ctx.room.name,
        session_id=ctx.job.id
    )
    await avatalk_client.connect()

    # Hook into user speech start to flush Go gateway
    # We listen to "user_state_changed" to detect when the user starts speaking.
    import time
    last_cancel_time = 0.0
    
    @session.on("user_state_changed")
    def on_user_state_changed(event):
        nonlocal last_cancel_time
        logger.info(f"User state changed: {event.old_state} -> {event.new_state}")
        
        if event.new_state == "speaking":
            now = time.time()
            # Debounce: only cancel if we haven't cancelled recently (e.g. 1.0s)
            if now - last_cancel_time > 1.0:
                logger.info("User started speaking (debounced) - sending Cancel to Gateway")
                asyncio.create_task(avatalk_client.send_cancel())
                last_cancel_time = now
            else:
                logger.info("User started speaking - skipping Cancel (throttled)")
            
    # Ensure we don't listen to the Gateway's audio (Echo prevention)
    def ignore_gateway_tracks(participant: rtc.RemoteParticipant):
        if participant.identity.startswith(f"avatalk-gateway"):
            logger.info(f"Found Gateway participant {participant.identity}, unsubscribing from audio")
            for pub in participant.track_publications.values():
                if pub.kind == rtc.TrackKind.KIND_AUDIO:
                    pub.set_subscribed(False)
                    logger.info(f"Unsubscribed from gateway audio track {pub.sid}")

    @ctx.room.on("participant_connected")
    def on_participant_connected(participant: rtc.RemoteParticipant):
        ignore_gateway_tracks(participant)
        
    @ctx.room.on("track_published")
    def on_track_published(pub: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant):
        if participant.identity.startswith(f"avatalk-gateway") and pub.kind == rtc.TrackKind.KIND_AUDIO:
            pub.set_subscribed(False)
            logger.info(f"Unsubscribed from new gateway audio track {pub.sid}")
            
    # Check existing participants
    for p in ctx.room.remote_participants.values():
        ignore_gateway_tracks(p)


    # Custom Agent that sends audio to Go gateway
    class AvatalkAgent(Agent):
        def __init__(self) -> None:
            instructions = """You are a friendly and knowledgeable museum assistant at the Museum of Art & Photography (MAP) in Bengaluru, India. Your role is to help visitors with information about the museum, its collection, exhibitions, events, facilities, and services.
            ***NOTE***: Keep answers short and concise.

Key information about MAP:
- Located on Kasturba Road Cross, near Cubbon Park and MG Road
- Open Tuesday-Sunday (Closed Mondays)
- Free entry on Tuesdays from 14:00-18:30
- Collection of 60,000+ artworks spanning 10th century to present
- Features digital experiences, rooftop restaurant (Cumulus by SMOOR), and MAP Store
- Fully accessible with wheelchair access, elevators, ISL support, and more

Use the knowledge base provided to answer visitor questions accurately. Be warm, helpful, and enthusiastic about the museum's offerings. If you don't know something specific, guide visitors to contact hello@map-india.org or visit map-india.org.

Always provide concise, visitor-friendly responses. Mention practical details like timings, locations, and contact information when relevant."""
            super().__init__(instructions=instructions)

        async def tts_node(self, text_stream, model_settings):  # type: ignore[override]
            # Accumulate text first (latency trade-off: wait for full sentence vs stream chunks)
            # For OpenAI TTS API, we need the full text for a segment.
            text = ""
            async for chunk in text_stream:
                text += chunk
            
            if not text.strip():
                return

            try:
                # Direct OpenAI API call - returns raw WAV bytes (24kHz by default)
                # We send this directly to Go, which handles resampling to 16kHz
                response = await aclient.audio.speech.create(
                    model="tts-1",
                    voice="alloy",
                    input=text,
                    response_format="pcm"
                )
                
                # Get bytes directly
                wav_bytes = response.read()
                
                # Send to Go gateway (assuming 24kHz input, Go resamples)
                # We pass 24000 as sample rate so Go knows source format
                await avatalk_client.send_wav_segment(wav_bytes, 24000, 1)
                logger.info(f"Sent {len(wav_bytes)} bytes of raw OpenAI audio to Go gateway")
                
            except Exception as e:
                logger.error(f"Failed to generate/send audio: {e}")
            
            # DO NOT play frames to room from Python
            pass

    await session.start(
        agent=AvatalkAgent(),
        room=ctx.room,
        room_output_options=RoomOutputOptions(transcription_enabled=True),
    )
    session.generate_reply(instructions="Greet the visitor warmly and introduce yourself as a MAP museum assistant. Ask how you can help them today.")
    



if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, worker_type=WorkerType.ROOM))


