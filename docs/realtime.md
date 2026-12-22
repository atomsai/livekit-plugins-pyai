# PyAI Omni for LiveKit Agents

Omni takes a caller’s speech and streams a spoken reply. It handles speech recognition, reasoning, synthesis and turn detection over one WebSocket. LiveKit connects the microphone and speaker, runs your Python tools and receives transcripts.

Use [Hear](stt.md) or [Speak](tts.md) separately to build a pipeline with your own language model.

## Run the office assistant

Use Python 3.12 and a [PyAI API key](https://console.pyai.com/) with the `omni:session` scope. Set `PYAI_API_KEY` in your shell or worker secret store. The example uses the PyAI account associated with that key. Keep the key on the worker.

For this review, install the source branch. PyPI version 0.1.4 includes Hear and Speak only.

```sh
git clone --depth 1 --branch feat/omni-realtime https://github.com/atomsai/livekit-plugins-pyai.git
cd livekit-plugins-pyai
python3.12 -m venv .venv
.venv/bin/python -m pip install . livekit-agents==1.8.9
.venv/bin/python demos/omni_agent.py console --no-text
```

Use headphones and allow microphone access. Console mode needs only the PyAI key. The [example](../demos/omni_agent.py) closes the session after 60 seconds.

1. Wait for the greeting. Ask “What time does the office open?”
2. Look for `LiveKit ran lookup_office_hours` in the worker output. The tool reads a local fixture. The answer should include 9 a.m. on weekdays.
3. Ask about closing time. While Omni is replying, interrupt with “Stop. Which days are you open?” Listen for playback to stop and for the weekday answer.

For a room, set `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` on the worker too. Run `.venv/bin/python demos/omni_agent.py dev` and join the room with a microphone. See [LiveKit’s realtime model guide](https://docs.livekit.io/agents/models/realtime/).

## Add Omni to a worker

Pass the realtime model as `llm`. Omni provides both audio directions. The worker can run without separate STT, TTS, VAD or language model credentials.

```python
from livekit.agents import Agent, AgentSession, JobContext
from livekit.plugins import pyai


async def entrypoint(ctx: JobContext):
    model = pyai.RealtimeModel(language="en", greeting="Hi! How can I help?")
    session = AgentSession(llm=model)
    ctx.add_shutdown_callback(model.aclose)
    await session.start(
        room=ctx.room,
        agent=Agent(instructions="Answer questions in one or two short sentences."),
    )
```

`pyai.Omni` is an alias for `pyai.RealtimeModel`. Each session has its own socket and conversation. Set instructions and tools before starting the session. Omit `greeting` to have the caller speak first.

| Option | Default | Purpose |
| --- | --- | --- |
| `api_key` | `PYAI_API_KEY` | Worker credential scoped for Omni |
| `language` | `"en"` | [Supported language code](https://docs.pyai.com/reference/language-support) |
| `voice` | Language default | PyAI voice ID. The example accepts `PYAI_VOICE` |
| `greeting` | Omitted | Opening line spoken by Omni |
| `read_only_tools` | Empty | Names of tools that only retrieve data |
| `base_url` | `https://api.pyai.com` | Trusted PyAI API origin |
| `http_session` | Managed by the plugin | Optional caller-owned `aiohttp.ClientSession` |

## Function calls

Register typed `@function_tool` functions on the LiveKit agent. The plugin sends their schemas to Omni. LiveKit validates arguments and executes the requested function. The plugin returns its result on the same socket, then Omni speaks the response. The plugin ignores repeated call IDs within a session.

Only declare a function in `read_only_tools` if it cannot change state. Other tools are declared as actions. Enforce authorization, confirmation and idempotency in your application for any action. Return a JSON-encoded object for structured results, including a receipt for a completed action. The [office assistant](../demos/omni_agent.py) demonstrates a read-only lookup with no external services. See [Omni tools](https://docs.pyai.com/guides/omni-tools).

## Audio and transcript behavior

- Feed mono microphone frames to LiveKit. The plugin resamples input to 24 kHz, sends 20 ms PCM16 frames including silence, and forwards incoming speech immediately at 24 kHz.
- Omni ends caller turns automatically. Use spoken input and the opening greeting. Text requests via `generate_reply()`, direct `say()`, manual turn commits, imported history and mid-session configuration changes are unsupported.
- A server flush interrupts LiveKit playback. The adapter ends a LiveKit reply stream at a turn boundary or after a 600 ms audio gap. Long pauses can split one spoken reply across LiveKit messages. This timer does not delay first audio.
- Use final `user_input_transcribed` events for accepted caller turns. A correction can reuse an earlier item ID. Assistant text describes synthesis input and can differ from what played before an interruption. See the [Omni wire protocol](https://docs.pyai.com/realtime/omni-protocol).

## Check the integration without credentials

From the installed checkout, run the following command to exercise the example’s actual LiveKit agent, Python tool and audio sink against a local WebSocket test server.

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_realtime.py' -v
```

The local server supplies scripted transcript and audio frames. Use the microphone steps above to check live voice quality and turn taking.
