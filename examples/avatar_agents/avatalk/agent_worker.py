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
from livekit.plugins import elevenlabs, deepgram, openai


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
    
    elevenlabs_api_key = os.getenv("ELEVEN_API_KEY")
    if not elevenlabs_api_key:
        raise ValueError("ELEVEN_API_KEY is not set")
    
    # Create plugin instances with direct API keys
    custom_stt = deepgram.STT(api_key=deepgram_api_key)
    custom_llm = openai.LLM(api_key=openai_api_key)
    custom_tts = elevenlabs.TTS(
        model="eleven_multilingual_v2",
        voice_id="nH3dKNst9otlofjj0qlP",
        api_key=elevenlabs_api_key,
    )
    
    session = AgentSession(
        # Speech-to-text (STT) - using direct Deepgram API
        stt=custom_stt,
        # Large Language Model (LLM) - using direct OpenAI API
        llm=custom_llm,
        # Text-to-speech (TTS) - using ElevenLabs
        tts=custom_tts,
        
        # VAD and turn detection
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

    # Load MAP Bengaluru knowledge base
    kb_path = os.path.join(os.path.dirname(__file__), "map_bengaluru_knowledgebase_v1.json")
    with open(kb_path, "r") as f:
        import json
        kb_data = json.load(f)
    
    # Custom Agent that sends audio to Go gateway
    class AvatalkAgent(Agent):
        def __init__(self) -> None:
            instructions = """You are a friendly and knowledgeable museum assistant at the Museum of Art & Photography (MAP) in Bengaluru, India. Your role is to help visitors with information about the museum, its collection, exhibitions, events, facilities, and services.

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
            # Buffer entire utterance, send to Go gateway, then play audio
            frames: list[rtc.AudioFrame] = []
            async for frame in super().tts_node(text_stream, model_settings):
                frames.append(frame)
            if not frames:
                return
            
            # Combine and resample to 16kHz mono for Go gateway
            combined = rtc.combine_audio_frames(frames)
            if combined.sample_rate != 16000 or combined.num_channels != 1:
                resampler = rtc.AudioResampler(
                    input_rate=combined.sample_rate,
                    output_rate=16000,
                    num_channels=1,
                    quality=rtc.AudioResamplerQuality.HIGH,
                )
                resampled_frames = resampler.push(combined)
                resampled_frames.extend(resampler.flush())
                if resampled_frames:
                    combined_16k = rtc.combine_audio_frames(resampled_frames)
                else:
                    combined_16k = combined
            else:
                combined_16k = combined
            
            # Convert to WAV and send to Go gateway
            wav_bytes = combined_16k.to_wav_bytes()
            try:
                await avatalk_client.send_wav_segment(wav_bytes, 16000, 1)
                logger.info("Sent audio to Go gateway for video generation")
            except Exception as e:
                logger.error(f"Failed to send audio to Go gateway: {e}")
            
            # Play frames to room with natural pacing
            for f in frames:
                yield f

    await session.start(
        agent=AvatalkAgent(),
        room=ctx.room,
        room_output_options=RoomOutputOptions(transcription_enabled=True),
    )
    session.generate_reply(instructions="Greet the visitor warmly and introduce yourself as a MAP museum assistant. Ask how you can help them today.")
    



if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, worker_type=WorkerType.ROOM))


