from __future__ import annotations

import asyncio
import io
import os
from dataclasses import dataclass
from typing import Optional

from PIL import Image

from livekit import rtc, api
from livekit.agents import (
    AgentSession,
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectOptions,
    get_job_context,
    utils,
)
from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities

from .ws_client import AvatalkWSClient


DEFAULT_SAMPLE_RATE = 16000
DEFAULT_IMG_SIZE = 256


@dataclass
class _BufferedSegment:
    sample_rate: int
    num_channels: int
    pcm_bytes: bytearray


class _TapAudioOutput(AudioOutput):
    """Transparent tee that mirrors audio without altering the main sink.

    Buffers rtc.AudioFrame objects, then combines and resamples to 16 kHz mono
    before emitting a WAV to the gateway at end-of-utterance.
    """

    def __init__(self, *, on_segment_ready, next_in_chain: AudioOutput, target_sr: int = 16000, target_ch: int = 1) -> None:
        super().__init__(
            label="AvatalkTap",
            next_in_chain=next_in_chain,
            sample_rate=None,
            capabilities=AudioOutputCapabilities(pause=next_in_chain.can_pause),
        )
        self._on_segment_ready = on_segment_ready
        self._frames: list[rtc.AudioFrame] = []
        self._target_sr = target_sr
        self._target_ch = target_ch
        self._resampler: rtc.AudioResampler | None = None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        self._frames.append(frame)
        await self.next_in_chain.capture_frame(frame)  # type: ignore[union-attr]

    def flush(self) -> None:
        if self.next_in_chain:
            self.next_in_chain.flush()
        return

    def clear_buffer(self) -> None:
        self._frames.clear()
        return

    def on_playback_finished(
        self,
        *,
        playback_position: float,
        interrupted: bool,
        synchronized_transcript: str | None = None,
    ) -> None:
        if not self._frames:
            return
        combined = rtc.combine_audio_frames(self._frames)
        # Resample/remix if needed
        if combined.sample_rate != self._target_sr or combined.num_channels != self._target_ch:
            if self._resampler is None:
                self._resampler = rtc.AudioResampler(
                    input_rate=combined.sample_rate,
                    output_rate=self._target_sr,
                    num_channels=self._target_ch,
                    quality=rtc.AudioResamplerQuality.HIGH,
                )
            resampled_frames = self._resampler.push(combined)
            resampled_frames.extend(self._resampler.flush())
            if resampled_frames:
                combined = rtc.combine_audio_frames(resampled_frames)

        wav_bytes = combined.to_wav_bytes()
        self._frames.clear()
        self._on_segment_ready(wav_bytes, self._target_sr, self._target_ch)
        return


def _pcm16_to_wav(pcm: bytearray, sample_rate: int, num_channels: int) -> bytes:
    # Minimal RIFF/WAVE header for PCM16
    byte_rate = sample_rate * num_channels * 2
    block_align = num_channels * 2
    data_size = len(pcm)
    riff_size = 36 + data_size
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write((riff_size).to_bytes(4, "little"))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write((16).to_bytes(4, "little"))  # PCM fmt chunk size
    buf.write((1).to_bytes(2, "little"))   # audio format PCM
    buf.write((num_channels).to_bytes(2, "little"))
    buf.write((sample_rate).to_bytes(4, "little"))
    buf.write((byte_rate).to_bytes(4, "little"))
    buf.write((block_align).to_bytes(2, "little"))
    buf.write((16).to_bytes(2, "little"))  # bits per sample
    buf.write(b"data")
    buf.write((data_size).to_bytes(4, "little"))
    buf.write(pcm)
    return buf.getvalue()


class AvatarSession:
    def __init__(
        self,
        *,
        ws_url: Optional[str] = None,
        auth_token: Optional[str] = None,
        img_size: Optional[int] = None,
        fps: Optional[int] = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        self._ws_url = ws_url or os.getenv("AVATALK_WS_URL")
        if not self._ws_url:
            raise ValueError("AVATALK_WS_URL must be set")
        self._auth_token = auth_token or os.getenv("AVATALK_AUTH")
        self._img_size = img_size or int(os.getenv("AVATALK_IMG_SIZE", str(DEFAULT_IMG_SIZE)))
        self._fps = fps or int(os.getenv("AVATALK_FPS", "16"))
        self._conn_options = conn_options

        self._video_source: Optional[rtc.VideoSource] = None
        self._video_pub: Optional[rtc.LocalTrackPublication] = None
        self._ws: Optional[AvatalkWSClient] = None
        self._first_frame_received: bool = False
        self._frame_queue: asyncio.Queue[tuple[bytes, str]] = asyncio.Queue()
        self._render_task: Optional[asyncio.Task] = None
        # Event for external consumers to wait until first frame arrives per utterance
        self.first_frame_event: asyncio.Event = asyncio.Event()
        # Event to signal that the first frame of a generatd sequence has been rendered
        self.first_frame_rendered_event: asyncio.Event = asyncio.Event()
        # Gated start so we can buffer frames and release when audio starts
        self.allow_video_event: asyncio.Event = asyncio.Event()

    async def start(self, agent_session: AgentSession, room: rtc.Room) -> None:
        # Ensure room is connected before publishing
        if not room.isconnected():
            connected_fut: asyncio.Future[None] = asyncio.get_event_loop().create_future()

            def _on_state_changed(state: rtc.ConnectionState) -> None:
                if room.isconnected() and not connected_fut.done():
                    connected_fut.set_result(None)

            room.on("connection_state_changed", _on_state_changed)
            await connected_fut

        # Publish a video track from the worker participant
        self._video_source = rtc.VideoSource(width=self._img_size, height=self._img_size)
        video_track = rtc.LocalVideoTrack.create_video_track("avatalk_avatar", self._video_source)
        video_options = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_CAMERA)
        self._video_pub = await room.local_participant.publish_track(video_track, video_options)

        # Start paced render loop
        self._render_task = asyncio.create_task(self._render_loop())

        # Seed the queue with placeholders if needed, or let render loop handle idle?
        # Actually, for idle loop to work via WS, we just rely on incoming frames.
        # But we need an initial placeholder until WS connects?
        # The render loop will wait for queue items.
        # Let's push some black frames initially or just wait.
        # The original code had a placeholder loop.
        # Let's keep a simple check: if queue is empty and we haven't received first frame, show black.
        # BUT, better to just let the WS idle frames come in.

        # Prepare WS connection
        # Try to include room/identity for observability on the gateway side
        try:
            job_ctx = get_job_context()
            local_identity = job_ctx.token_claims().identity
            room_name = room.name
        except Exception:
            local_identity = room.local_participant.identity
            room_name = room.name

        self._ws = AvatalkWSClient(
            url=self._ws_url,
            auth_token=self._auth_token,
            query={"room": room_name, "identity": local_identity},
            fps=self._fps,
        )

        # Frame callback: decode JPEG → RGBA → push to queue
        def _on_frame(jpeg_bytes: bytes, stream: str) -> None:
            if not self._video_source:
                return
            with Image.open(io.BytesIO(jpeg_bytes)) as im:
                if im.mode != "RGBA":
                    im = im.convert("RGBA")
                if im.size != (self._img_size, self._img_size):
                    im = im.resize((self._img_size, self._img_size))
                rgba = im.tobytes()
            
            self._frame_queue.put_nowait((rgba, stream))
            
            if stream == "generated":
                if not self.first_frame_event.is_set():
                    self.first_frame_event.set()

        await self._ws.connect(on_frame=_on_frame)

        # Audio mirroring disabled to preserve exact room playback timing.
        # We'll add a TTS-stage mirror (out-of-band) separately.

    async def _render_loop(self) -> None:
        if not self._video_source:
            return
        
        # Initial placeholder (black)
        color = bytes([0, 0, 0, 255])
        buf = bytearray(self._img_size * self._img_size * 4)
        buf[:] = color * self._img_size * self._img_size
        frame = rtc.VideoFrame(self._img_size, self._img_size, rtc.VideoBufferType.RGBA, buf)
        self._video_source.capture_frame(frame)

        interval = 1.0 / self._fps
        next_tick = asyncio.get_event_loop().time() + interval

        while True:
            try:
                # Wait for next frame
                rgba, stream = await self._frame_queue.get()
                
                # If it's a generated frame, enforce the gate
                if stream == "generated":
                    await self.allow_video_event.wait()
                
                frame = rtc.VideoFrame(self._img_size, self._img_size, rtc.VideoBufferType.RGBA, rgba)
                self._video_source.capture_frame(frame)

                if stream == "generated" and not self.first_frame_rendered_event.is_set():
                    self.first_frame_rendered_event.set()
                
                # Drift-corrected pacing
                now = asyncio.get_event_loop().time()
                delay = next_tick - now
                if delay > 0:
                    await asyncio.sleep(delay)
                
                # Advance target time
                next_tick += interval
                # Safety: if we fell waaaaay behind (e.g. stalled for 1s), jump ahead
                # to avoid a burst of 0-sleep frames to catch up.
                if next_tick < now - 0.5:
                    next_tick = now + interval
                
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(0.1)

    async def start_video_now(self) -> None:
        """Signal that audio has started and generated frames can be rendered."""
        if not self.allow_video_event.is_set():
            self.allow_video_event.set()

    async def aclose(self) -> None:
        if self._ws:
            await self._ws.close()
        if self._video_pub:
            await self._video_pub.unpublish()
        if self._render_task:
            self._render_task.cancel()
            try:
                await self._render_task
            except asyncio.CancelledError:
                pass

