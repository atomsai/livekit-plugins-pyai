"""PyAI Omni speech-to-speech adapter for LiveKit Agents."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Iterable
from contextlib import suppress
from typing import Any

import aiohttp
from livekit import rtc
from livekit.agents import NOT_GIVEN, NotGivenOr, llm, utils
from pyai import PyAI

_RATE = 24000
_FRAME_BYTES = _RATE * 2 // 50  # 20 ms of mono PCM16
_REPLY_IDLE = 0.6


def _control(data: dict) -> bytes:
    return b"\x03" + json.dumps(data, allow_nan=False).encode()


def _decode_control(frame: bytes) -> dict:
    if frame[:1] != b"\x03":
        raise llm.RealtimeError("Expected an Omni control frame")
    data = json.loads(frame[1:])
    if not isinstance(data, dict):
        raise llm.RealtimeError("Invalid Omni event")
    if data.get("event") == "error":
        raise llm.RealtimeError("Omni returned an error. Check the key, voice, language and tools.")
    return data


async def _items(*items: Any):
    for item in items:
        yield item


class RealtimeModel(llm.RealtimeModel):
    """Run one Omni WebSocket per LiveKit session with server-side turn detection."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.pyai.com",
        voice: str | None = None,
        language: str = "en",
        greeting: str | None = None,
        read_only_tools: Iterable[str] = (),
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                message_truncation=False,
                turn_detection=True,
                user_transcription=True,
                auto_tool_reply_generation=True,
                audio_output=True,
                manual_function_calls=False,
            )
        )
        key = api_key or os.getenv("PYAI_API_KEY")
        if not key:
            raise ValueError("Set PYAI_API_KEY or pass api_key to RealtimeModel")
        with PyAI(api_key=key, base_url=base_url) as client:
            self._url = client.realtime_url()
            self._protocols = client.realtime_subprotocols()
        self._http = http_session
        self._voice = voice
        self._language = language
        self._greeting = greeting
        self._read_only = frozenset(read_only_tools)
        self._sessions: set[RealtimeSession] = set()

    @property
    def model(self) -> str:
        return "pyai-omni"

    @property
    def provider(self) -> str:
        return "PyAI"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        if turn_detection_disabled:
            raise llm.RealtimeError("Omni requires server-side turn detection")
        session = RealtimeSession(self)
        self._sessions.add(session)
        return session

    async def aclose(self) -> None:
        await asyncio.gather(*(s.aclose() for s in list(self._sessions)))


class RealtimeSession(llm.RealtimeSession):
    def __init__(self, model: RealtimeModel) -> None:
        super().__init__(model)
        self._model = model
        self._instructions = ""
        self._tools = llm.ToolContext([])
        self._pending: dict[str, str] = {}
        self._seen: set[str] = set()
        self._task: asyncio.Task | None = None
        self._ready: asyncio.Future | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._closed = False
        self._pcm = bytearray()
        self._resampler: rtc.AudioResampler | None = None
        self._input_rate = _RATE
        self._flush = False
        self._audio: utils.aio.Chan[rtc.AudioFrame] | None = None
        self._text: utils.aio.Chan[str] | None = None
        self._messages: utils.aio.Chan[llm.MessageGeneration] | None = None
        self._discard_audio = False
        self._advisories: list[str] = []
        self._idle: asyncio.TimerHandle | None = None
        self._speaking = False
        self._partial = ""
        self._item_id = utils.shortuuid("item_")
        self._turn_ids: dict[int, str] = {}

    @property
    def chat_ctx(self) -> llm.ChatContext:
        # Omni owns the conversation. LiveKit appends new function outputs here.
        return llm.ChatContext.empty()

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools

    async def update_instructions(self, instructions: str) -> None:
        if self._task and instructions != self._instructions:
            raise llm.RealtimeError("Set instructions before starting Omni")
        self._instructions = instructions

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        if self._task:
            raise llm.RealtimeError("Set tools before starting Omni")
        if any(not isinstance(t, llm.FunctionTool) for t in tools):
            raise llm.RealtimeError("Omni supports typed LiveKit function tools")
        self._tools = llm.ToolContext(tools)

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        for item in chat_ctx.items:
            if not isinstance(item, llm.FunctionCallOutput):
                raise llm.RealtimeError("Omni does not support importing chat history")
            if item.call_id not in self._pending:
                continue
            if item.name and item.name != self._pending[item.call_id]:
                raise llm.RealtimeError("Mismatched Omni function result")
            if not self._ws or self._closed:
                raise llm.RealtimeError("Omni closed before the tool returned")
            result: dict = {"type": "tool_result", "call_id": item.call_id}
            if item.is_error:
                result["error"] = "Tool execution failed"
            else:
                result["result"] = item.output
                with suppress(json.JSONDecodeError):
                    structured = json.loads(item.output)
                    if isinstance(structured, (dict, list)):
                        result["result"] = structured
            del self._pending[item.call_id]
            await self._ws.send_bytes(_control(result))

    def update_options(self, *, tool_choice=NOT_GIVEN) -> None:
        if utils.is_given(tool_choice) and tool_choice not in (None, "auto"):
            raise llm.RealtimeError("Omni selects tools automatically")

    async def _update_session(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        chat_ctx: NotGivenOr[llm.ChatContext] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> None:
        # LiveKit supplies all three together. Send a single configure before audio.
        if utils.is_given(instructions):
            await self.update_instructions(instructions)
        if utils.is_given(chat_ctx):
            await self.update_chat_ctx(chat_ctx)
        if utils.is_given(tools):
            await self.update_tools(tools)
        await self.start()

    async def start(self) -> None:
        """Open the socket after configuration. AgentSession does this automatically."""
        if self._closed:
            raise llm.RealtimeError("Omni session is closed")
        if self._ready is None:
            self._ready = asyncio.get_running_loop().create_future()
            self._task = asyncio.create_task(self._run())
        try:
            # Resume LiveKit before the receiver drains a buffered greeting.
            # Shielding the future adds an extra event-loop hop, losing turn 0.
            await self._ready
        except BaseException:
            await self.aclose()
            raise

    async def _connect(self, http: aiohttp.ClientSession) -> None:
        model = self._model
        schemas = []
        for name, tool in self._tools.function_tools.items():
            schema = llm.utils.build_legacy_openai_schema(tool)["function"]
            schema["side_effect"] = "read" if name in model._read_only else "action"
            schemas.append(schema)
        self._ws = await http.ws_connect(
            model._url,
            protocols=model._protocols,
            heartbeat=20,
            max_msg_size=1024 * 1024,
        )
        hello = _decode_control(await self._ws.receive_bytes())
        if (
            hello.get("event") != "hello"
            or hello.get("audio_out") != "pcm16@24000"
            or hello.get("audio_in", "pcm16@24000") != "pcm16@24000"
        ):
            raise llm.RealtimeError("Expected Omni PCM16 at 24 kHz")
        await self._ws.send_bytes(
            _control(
                PyAI.omni_configure_frame(
                    persona=self._instructions,
                    voice_id=model._voice,
                    language=model._language,
                    greeting=model._greeting,
                    tools=schemas,
                )
            )
        )
        while True:
            ack = _decode_control(await self._ws.receive_bytes())
            if ack.get("event") == "configured":
                break
        if (
            ack.get("audio_out", "pcm16@24000") != "pcm16@24000"
            or ack.get("language_fallback")
            or ack.get("language_active", model._language) != model._language
            or ack.get("tools", 0) != len(schemas)
        ):
            raise llm.RealtimeError("Omni could not serve the requested audio, language or tools")

    async def _run(self) -> None:
        assert self._ready is not None
        http = self._model._http or aiohttp.ClientSession()
        tasks: list[asyncio.Task] = []
        try:
            await asyncio.wait_for(self._connect(http), timeout=12)
            self._ready.set_result(None)
            tasks = [asyncio.create_task(self._send_audio()), asyncio.create_task(self._receive())]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except Exception as exc:
            # Keep transport exceptions and provider payloads out of LiveKit logs.
            if isinstance(exc, llm.RealtimeError):
                error = exc
            elif isinstance(exc, aiohttp.WSServerHandshakeError):
                error = llm.RealtimeError(f"Omni handshake failed (HTTP {exc.status})")
            else:
                error = llm.RealtimeError(f"Omni stream failed ({type(exc).__name__})")
            if not self._ready.done():
                self._ready.set_exception(error)
            elif not self._closed:
                self.emit(
                    "error",
                    llm.RealtimeModelError(
                        timestamp=time.time(),
                        label=self._model.label,
                        error=error,
                        recoverable=False,
                    ),
                )
        finally:
            self._closed = True
            self._finish_reply()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                if self._ws and not self._ws.closed:
                    with suppress(aiohttp.ClientError, OSError, asyncio.TimeoutError):
                        await asyncio.wait_for(
                            self._ws.send_bytes(_control({"type": "session_ending"})), 1
                        )
                    await self._ws.close()
            finally:
                if self._model._http is None:
                    await http.close()
                self._model._sessions.discard(self)

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if self._closed:
            return
        if frame.num_channels != 1:
            raise ValueError("Omni requires mono audio")
        if frame.sample_rate != self._input_rate:
            self._input_rate = frame.sample_rate
            self._resampler = (
                None
                if frame.sample_rate == _RATE
                else rtc.AudioResampler(
                    input_rate=frame.sample_rate,
                    output_rate=_RATE,
                    num_channels=1,
                )
            )
        for chunk in self._resampler.push(frame) if self._resampler else [frame]:
            self._pcm.extend(chunk.data.cast("B"))
        # Drop stale microphone input if the transport stalls for over two seconds.
        del self._pcm[: -(_RATE * 4)]

    async def _send_audio(self) -> None:
        assert self._ws is not None
        # Silence advances Omni's turn detector even when the microphone is muted.
        deadline = time.monotonic()
        while True:
            if self._flush:
                self._flush = False
                await self._ws.send_bytes(_control({"type": "flush"}))
            pcm = self._pcm[:_FRAME_BYTES]
            del self._pcm[:_FRAME_BYTES]
            await self._ws.send_bytes(PyAI.omni_audio_frame(pcm.ljust(_FRAME_BYTES, b"\0")))
            deadline = max(deadline + 0.02, time.monotonic())
            await asyncio.sleep(deadline - time.monotonic())

    async def _receive(self) -> None:
        assert self._ws is not None
        async for msg in self._ws:
            if msg.type != aiohttp.WSMsgType.BINARY:
                raise llm.RealtimeError("Expected binary Omni frames")
            tag, body = msg.data[:1], msg.data[1:]
            if tag == b"\x01" and body and not self._discard_audio:
                self._on_audio(body)
            elif tag == b"\x02":
                delta = PyAI.omni_transcript_body(body)
                if delta:
                    if self._audio is None:
                        self._speech_started()
                    self._partial += delta["text"]
                    self._transcribe(self._item_id, self._partial, False)
            elif tag == b"\x03":
                event = _decode_control(msg.data)
                if event.get("event") in ("session_ending", "session_end", "end_call"):
                    return
                await self._on_event(event)
        if not self._closed:
            raise llm.RealtimeError(f"Omni disconnected (code {self._ws.close_code})")

    def _speech_started(self) -> None:
        if not self._speaking:
            self._speaking = True
            self.emit("input_speech_started", llm.InputSpeechStartedEvent())

    def _speech_stopped(self) -> None:
        if self._speaking:
            self._speaking = False
            self.emit(
                "input_speech_stopped",
                llm.InputSpeechStoppedEvent(
                    user_transcription_enabled=True,
                ),
            )

    def _transcribe(self, item_id: str, text: str, final: bool) -> None:
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=item_id,
                transcript=text,
                is_final=final,
            ),
        )

    async def _on_event(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "caller_transcript" and event.get("role") == "user" and event.get("final"):
            turn = event["turn"]
            if turn in self._turn_ids:
                return
            self._speech_stopped()
            item_id = self._turn_ids.get(event.get("replaces_turn"), self._item_id)
            self._turn_ids[turn] = item_id
            self._transcribe(item_id, event["text"], True)
            self._partial = ""
            self._item_id = utils.shortuuid("item_")
        elif kind == "turn_begin":
            self._discard_audio = False
            self._speech_stopped()
            self._finish_reply()
        elif kind == "flush":
            self._discard_audio = False
            self._finish_reply(discard=True)
            if event.get("reason") != "client_flush":
                self._speech_started()
        elif kind == "transcript" and event.get("role") == "assistant" and event.get("text"):
            if self._text is None:
                self._advisories.append(event["text"])
            else:
                self._text.send_nowait(event["text"])
        elif kind == "tool_call":
            await self._on_tool_call(event)

    async def _on_tool_call(self, event: dict) -> None:
        assert self._ws is not None
        call_id, name = event.get("call_id"), event.get("name")
        if not isinstance(call_id, str) or not call_id or call_id in self._seen:
            return
        self._seen.add(call_id)
        args = event.get("arguments", {})
        if isinstance(args, str):
            with suppress(json.JSONDecodeError):
                args = json.loads(args)
        try:
            encoded = json.dumps(args, allow_nan=False)
        except ValueError:
            encoded = ""
        if (
            not isinstance(args, dict)
            or not isinstance(name, str)
            or name not in self._tools.function_tools
            or not encoded
            or len(encoded) > 65536
        ):
            await self._ws.send_bytes(
                _control(
                    {
                        "type": "tool_result",
                        "call_id": call_id,
                        "error": "Invalid tool or arguments",
                    }
                )
            )
            return
        self._speech_stopped()
        self._finish_reply()
        self._pending[call_id] = name
        call = llm.FunctionCall(call_id=call_id, name=name, arguments=encoded)
        self.emit(
            "generation_created",
            llm.GenerationCreatedEvent(
                message_stream=_items(),
                function_stream=_items(call),
                user_initiated=False,
            ),
        )

    def _on_audio(self, pcm: bytes) -> None:
        if len(pcm) % 2:
            raise llm.RealtimeError("Invalid PCM16 payload")
        if self._audio is None:
            self._speech_stopped()
            self._audio = utils.aio.Chan()
            self._text = utils.aio.Chan()
            modalities = asyncio.get_running_loop().create_future()
            modalities.set_result(["audio", "text"])
            message = llm.MessageGeneration(
                message_id=utils.shortuuid("item_"),
                text_stream=self._text,
                audio_stream=self._audio,
                modalities=modalities,
            )
            # LiveKit monitors the outer stream to decide when interrupt() is needed.
            self._messages = utils.aio.Chan()
            self._messages.send_nowait(message)
            self.emit(
                "generation_created",
                llm.GenerationCreatedEvent(
                    message_stream=self._messages,
                    function_stream=_items(),
                    user_initiated=False,
                ),
            )
            for text in self._advisories:
                self._text.send_nowait(text)
            self._advisories.clear()
        self._audio.send_nowait(
            rtc.AudioFrame(
                data=pcm,
                sample_rate=_RATE,
                num_channels=1,
                samples_per_channel=len(pcm) // 2,
            )
        )
        # Native Omni has no mandatory last-PCM marker. Only close the LiveKit
        # streams after a gap. The first frame is forwarded immediately.
        if self._idle:
            self._idle.cancel()
        self._idle = asyncio.get_running_loop().call_later(_REPLY_IDLE, self._finish_reply)

    def _finish_reply(self, *, discard: bool = False) -> None:
        if self._idle:
            self._idle.cancel()
            self._idle = None
        self._advisories.clear()
        if self._audio is not None and self._text is not None:
            if discard:
                while not self._audio.empty():
                    self._audio.recv_nowait()
                while not self._text.empty():
                    self._text.recv_nowait()
            self._audio.close()
            self._text.close()
            self._audio = self._text = None
        if self._messages is not None:
            self._messages.close()
            self._messages = None

    def interrupt(self) -> None:
        if self._audio is not None:
            self._flush = True
            self._discard_audio = True
            self._finish_reply(discard=True)

    def clear_audio(self) -> None:
        self._pcm.clear()
        self._resampler = None
        self._input_rate = _RATE

    def commit_audio(self) -> None:
        # Server-side turn detection runs on the continuous audio stream.
        pass

    def push_video(self, frame: rtc.VideoFrame) -> None:
        pass

    def truncate(self, **kwargs: Any) -> None:
        pass

    def generate_reply(self, **kwargs: Any) -> asyncio.Future[llm.GenerationCreatedEvent]:
        raise llm.RealtimeError("Use Omni's greeting or speak into the microphone")

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            if self._ready and not self._ready.done():
                self._ready.cancel()
            if self._task:
                self._task.cancel()
        if self._task:
            with suppress(asyncio.CancelledError):
                await self._task
        self._model._sessions.discard(self)
