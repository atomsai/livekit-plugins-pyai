"""A real LiveKit agent connected to a loopback Omni peer. No cloud keys needed."""

import asyncio
import json
import unittest

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
from livekit import rtc
from livekit.agents import AgentSession, llm
from livekit.agents.voice import io
from livekit.plugins import pyai

from demos.omni_agent import office_agent


class Microphone(io.AudioInput):
    def __init__(self):
        super().__init__(label="test microphone")
        self.frames = asyncio.Queue()

    async def __anext__(self):
        return await self.frames.get()


class Speaker(io.AudioOutput):
    def __init__(self):
        super().__init__(label="test", capabilities=io.AudioOutputCapabilities(pause=False))
        self.frames = asyncio.Queue()
        self.cleared = asyncio.Event()
        self.finished = asyncio.Event()
        self.duration = 0.0

    async def capture_frame(self, frame):
        await super().capture_frame(frame)
        self.duration += frame.duration
        self.frames.put_nowait(frame)

    def flush(self):
        super().flush()
        if self.duration:
            self.on_playback_finished(playback_position=self.duration, interrupted=False)
            self.finished.set()
            self.duration = 0

    def clear_buffer(self):
        self.cleared.set()
        if self.duration:
            self.on_playback_finished(playback_position=0.0, interrupted=True)
            self.duration = 0


class OmniTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app = web.Application()
        app.router.add_get("/v1/omni", self.handle)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.model = pyai.Omni(
            api_key="offline-test",
            base_url=str(self.server.make_url("/")),
            greeting="Welcome!",
            read_only_tools=["lookup_office_hours"],
        )
        self.addAsyncCleanup(self.model.aclose)
        self.controls = asyncio.Queue()
        self.audio = asyncio.Queue()
        self.overrides = {}
        self.send_greeting = False
        self.ended = asyncio.Event()

    async def event(self, kind, **kwargs):
        await self.ws.send_bytes(b"\x03" + json.dumps({"event": kind, **kwargs}).encode())

    async def handle(self, request):
        self.request = request
        self.ws = web.WebSocketResponse(protocols=["pyai.v1"])
        await self.ws.prepare(request)
        await self.event("hello", audio_in="pcm16@24000", audio_out="pcm16@24000")
        await self.event("session_started")
        frame = await self.ws.receive_bytes()
        self.config = json.loads(frame[1:]) if frame[:1] == b"\x03" else {}
        ack = dict(language_active="en", audio_out="pcm16@24000", tools=len(self.config["tools"]))
        await self.event("configured", **{**ack, **self.overrides})
        if self.send_greeting:
            await self.event("transcript", role="assistant", text="Welcome!", final=True)
            await self.ws.send_bytes(b"\x01" + b"\x3f\x00" * 480)
        async for msg in self.ws:
            if msg.type != aiohttp.WSMsgType.BINARY:
                break
            if msg.data[:1] == b"\x01":
                self.audio.put_nowait(msg.data[1:])
            elif msg.data[:1] == b"\x03":
                self.controls.put_nowait(json.loads(msg.data[1:]))
        self.ended.set()
        return self.ws

    async def next_speech(self):
        while True:
            pcm = await self.audio.get()
            if any(pcm):
                return pcm

    async def test_agent_executes_example_tool_and_plays_audio(self):
        session = AgentSession(llm=self.model)
        self.addAsyncCleanup(session.aclose)
        self.send_greeting = True
        mic = Microphone()
        session.input.audio = mic
        speaker = Speaker()
        session.output.audio = speaker
        calls = []
        session.on("function_tools_executed", lambda ev: calls.extend(ev.function_calls))
        await session.start(agent=office_agent())
        self.assertEqual(self.config["type"], "configure")
        self.assertIn("receptionist", self.config["persona"])
        self.assertEqual(self.config["greeting"], "Welcome!")
        self.assertEqual(self.config["tools"][0]["side_effect"], "read")
        self.assertEqual(self.config["tools"][0]["parameters"]["type"], "object")
        greeting = await asyncio.wait_for(speaker.frames.get(), 2)
        self.assertEqual(greeting.data[0], 63)
        await asyncio.wait_for(speaker.finished.wait(), 2)
        speaker.cleared.clear()

        mic.frames.put_nowait(rtc.AudioFrame(b"\x2a\x00" * 480, 24000, 1, 480))
        self.assertEqual(await asyncio.wait_for(self.next_speech(), 2), b"\x2a\x00" * 480)
        await self.ws.send_bytes(b"\x02When do you open?")
        await self.event(
            "caller_transcript", role="user", text="When do you open?", turn=1, final=True
        )
        await self.event("turn_begin", turn=1)
        for _ in range(2):
            await self.event("tool_call", call_id="a1", name="lookup_office_hours", arguments="{}")
        result = await asyncio.wait_for(self.controls.get(), 4)
        self.assertEqual(result["type"], "tool_result")
        self.assertEqual(result["call_id"], "a1")
        self.assertEqual(result["result"]["opens"], "9 a.m.")
        self.assertEqual(len(calls), 1)

        await self.event("transcript", role="assistant", text="We open at nine.", final=True)
        await self.ws.send_bytes(b"\x01" + b"\x7f\x00" * 480)
        frame = await asyncio.wait_for(speaker.frames.get(), 3)
        self.assertEqual((frame.sample_rate, frame.num_channels, frame.data[0]), (24000, 1, 127))
        await self.event("flush")
        await asyncio.wait_for(speaker.cleared.wait(), 2)
        self.assertTrue(self.controls.empty())

    async def test_wire_resampling_and_clean_shutdown(self):
        s = self.model.session()
        await s.start()
        self.assertEqual(dict(self.request.query), {"format": "pcm16", "rate": "24000"})
        self.assertEqual(
            [token.strip() for token in self.request.headers["Sec-WebSocket-Protocol"].split(",")],
            ["pyai.v1", "pyai-key.offline-test"],
        )
        self.assertEqual(await asyncio.wait_for(self.audio.get(), 1), bytes(960))
        s.push_audio(rtc.AudioFrame(b"\x00\x10" * 1600, 16000, 1, 1600))
        audio = await asyncio.wait_for(self.next_speech(), 2)
        self.assertEqual(len(audio), 960)
        self.assertTrue(any(audio))
        await s.aclose()
        await asyncio.wait_for(self.ended.wait(), 1)
        self.assertEqual(self.controls.get_nowait(), {"type": "session_ending"})

    async def test_transcript_roles_replacement_and_local_interrupt(self):
        s = self.model.session()
        events, replies = [], asyncio.Queue()
        s.on("input_audio_transcription_completed", events.append)
        s.on("generation_created", replies.put_nowait)
        await s.start()
        await self.ws.send_bytes(b'\x02{"text":"hello"}')
        await self.event("caller_transcript", turn=1, role="user", text="Hello", final=True)
        await self.event(
            "caller_transcript",
            turn=2,
            replaces_turn=1,
            role="user",
            text="Hello again",
            final=True,
        )
        await self.event("transcript", role="assistant", text="Hi!", final=True)
        await self.ws.send_bytes(b"\x01" + bytes(960))
        reply = await asyncio.wait_for(replies.get(), 1)
        message = await anext(reply.message_stream)
        self.assertEqual(
            [e.transcript for e in events], ['{"text":"hello"}', "Hello", "Hello again"]
        )
        self.assertEqual([e.is_final for e in events], [False, True, True])
        self.assertEqual(len({e.item_id for e in events}), 1)
        self.assertEqual(await anext(message.text_stream), "Hi!")
        self.assertEqual((await anext(message.audio_stream)).samples_per_channel, 480)
        s.interrupt()
        self.assertEqual(await asyncio.wait_for(self.controls.get(), 1), {"type": "flush"})
        self.assertEqual([x async for x in message.audio_stream], [])
        # A late packet in flight must not resurrect the interrupted generation.
        await self.ws.send_bytes(b"\x01" + bytes(960))
        await self.event("flush", reason="client_flush")
        await self.event("turn_begin", turn=3)
        await self.ws.send_bytes(b"\x01" + b"\x44\x00" * 480)
        followup = await asyncio.wait_for(replies.get(), 1)
        second = await anext(followup.message_stream)
        self.assertEqual((await anext(second.audio_stream)).data[0], 68)

    async def test_bad_tool_calls_and_disconnect(self):
        s = self.model.session()
        await s.update_tools(office_agent().tools)
        errors, replies = asyncio.Queue(), []
        s.on("error", errors.put_nowait)
        s.on("generation_created", replies.append)
        await s.start()
        for name, args in [("unknown", {}), ("lookup_office_hours", "[]")]:
            await self.event("tool_call", name=name, call_id=name, arguments=args)
            reply = await asyncio.wait_for(self.controls.get(), 1)
            self.assertEqual(reply["call_id"], name)
            self.assertIn("error", reply)
        self.assertEqual(replies, [])
        await self.ws.close(code=1011)
        error = await asyncio.wait_for(errors.get(), 1)
        self.assertFalse(error.recoverable)
        self.assertNotIn("offline-test", str(error.error))

    async def test_reject_mismatched_config_before_streaming(self):
        self.overrides["language_fallback"] = True
        with self.assertRaises(llm.RealtimeError):
            await self.model.session().start()
        self.assertTrue(self.audio.empty())
