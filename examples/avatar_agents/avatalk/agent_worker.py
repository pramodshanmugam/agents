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
from livekit.plugins import deepgram, openai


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
                    try:
                        data = json.loads(msg.data)
                        msg_type = data.get("type", "unknown")
                        # Only log message type, not content (AudioData contains large base64 images)
                        if msg_type not in ["AudioData", "Frame"]:
                            logger.debug(f"Received {msg_type} from Go gateway")
                    except json.JSONDecodeError:
                        logger.warning(f"Received non-JSON message: {msg.data[:50]}...")
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    logger.error(f"WebSocket error: {self.ws.exception()}")
                    break
        except Exception as e:
            logger.error(f"Error reading WebSocket messages: {e}")
    
    async def send_pcm_frame(self, pcm_bytes: bytes, sample_rate: int, num_channels: int, timestamp: int = 0):
        """Send raw PCM frame to Go gateway as binary message"""
        # Reconnect if WebSocket is closed or not connected
        if not self.ws or self.ws.closed:
            logger.info("WebSocket closed, reconnecting...")
            try:
                if self.session and not self.session.closed:
                    await self.session.close()
                await self.connect()  # Reconnect
            except Exception as e:
                logger.error(f"Failed to reconnect: {e}")
                return
            
        if not self.ws:
            logger.error("WebSocket not connected")
            return
            
        # Create binary payload
        # Header: [Message Type (1 byte)] [Reserved (3 bytes)]
        # Type 0x01 = data
        header = bytearray([0x01, 0x00, 0x00, 0x00]) 
        payload = header + pcm_bytes
        
        # Send as binary message
        try:
            await self.ws.send_bytes(payload)
        except Exception as e:
            logger.error(f"Failed to send PCM frame: {e}")
    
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
            """
            Stream PCM audio frames directly to Go gateway.
            Resamples to 16000Hz to match gateway expectations.
            """
            resampler = None
            try:
                async for frame in super().tts_node(text_stream, model_settings):
                    if resampler is None:
                        resampler = rtc.AudioResampler(input_rate=frame.sample_rate, output_rate=16000)

                    # Resample to 16kHz
                    # AudioResampler.push returns a list of AudioFrames (usually one)
                    resampled_frames = resampler.push(frame)
                    for resampled_frame in resampled_frames:
                        await avatalk_client.send_pcm_frame(
                            pcm_bytes=resampled_frame.data,
                            sample_rate=resampled_frame.sample_rate,
                            num_channels=resampled_frame.num_channels
                        )
                
                # Flush resampler
                if resampler:
                    flush_frames = resampler.flush()
                    for resampled_frame in flush_frames:
                        await avatalk_client.send_pcm_frame(
                            pcm_bytes=resampled_frame.data,
                            sample_rate=resampled_frame.sample_rate,
                            num_channels=resampled_frame.num_channels
                        )
                    
            except Exception as e:
                logger.error(f"TTS Node Error: {e}")
            
            # DO NOT play frames to room from Python
            # Use Go gateway for aligned audio/video playback
            pass

    await session.start(
        agent=AvatalkAgent(),
        room=ctx.room,
        room_output_options=RoomOutputOptions(transcription_enabled=True),
    )
    session.generate_reply(instructions="Greet the visitor warmly and introduce yourself as a MAP museum assistant. Ask how you can help them today.")
    



if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, worker_type=WorkerType.ROOM))


