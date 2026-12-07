# PyAI Hear and Speak for LiveKit Agents

Add speech recognition and synthesis to a Python LiveKit agent. Hear streams interim and final transcripts and can transcribe a recorded buffer. Speak streams mono PCM audio to the agent as PyAI generates it.

## Install

```sh
python -m pip install livekit-plugins-pyai==0.1.3
```

The plugin supports Python 3.10 or newer. Set `PYAI_API_KEY` in the worker environment. The key needs `hear:stream` for microphone input, `hear:transcribe` for batch recognition, and `speak:synthesize` for spoken replies. [Create a PyAI API key](https://console.pyai.com/).

In an existing LiveKit agent, pass the speech components alongside your language model and voice activity detector.

```python
from livekit.agents import AgentSession
from livekit.plugins import pyai

session = AgentSession(
    stt=pyai.STT(),
    llm=llm,
    tts=pyai.TTS(voice="stock_emma_en_gb"),
    vad=vad,
)
```

[Hear provider guide](docs/stt.md) · [Speak provider guide](docs/tts.md) · [Complete voice agent](demos/livekit_agent.py)

## Run a conversation

The example connects Hear, OpenAI, Silero voice activity detection, and Speak. Use Python 3.12 and set `PYAI_API_KEY` and `OPENAI_API_KEY` in your shell. The example uses your provider accounts for the conversation.

```sh
git clone --depth 1 https://github.com/atomsai/livekit-plugins-pyai.git
cd livekit-plugins-pyai/demos
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-livekit.txt
.venv/bin/python livekit_agent.py download-files
.venv/bin/python livekit_agent.py console
```

Select microphone input if prompted. Listen for the greeting, ask a short question, and listen for the spoken reply. The demo closes the session after 60 seconds by default. Set `DEMO_SECONDS` to change the duration or `PYAI_VOICE` to choose another streaming-capable voice.

For a LiveKit room, also set `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET`. Run `.venv/bin/python livekit_agent.py dev` and connect a participant with a microphone. [LiveKit room setup](https://docs.pyai.com/guides/livekit-agents).

## STT, `pyai.STT(...)`

| arg | default | notes |
|-----|---------|-------|
| `api_key` | `$PYAI_API_KEY` | opaque PyAI key |
| `base_url` | `https://api.pyai.com` | API base |
| `model` | `pyai-hear` | STT model |
| `language` | omitted (automatic) | Optional supported language code |
| `sample_rate` | `16000` | inbound frames are resampled to this |

Streams audio to the PyAI Hear socket and emits LiveKit `INTERIM_TRANSCRIPT`
(PyAI `partial`/`speech_final`) and `FINAL_TRANSCRIPT` (PyAI corrected `final`).
A batch `recognize()` path uses the sync transcription endpoint.

## TTS, `pyai.TTS(voice=..., ...)`

| arg | default | notes |
|-----|---------|-------|
| `voice` | _(required)_ | a streaming-capable `voice_id` from `GET /v1/voices` |
| `api_key` | `$PYAI_API_KEY` | opaque PyAI key |
| `base_url` | `https://api.pyai.com` | API base |
| `model` | `pyai-speak` | TTS model |
| `sample_rate` | `24000` | output PCM rate |

Requests `response_format: pcm` at the session sample rate and streams the raw
PCM into the agent's audio output as chunks arrive. End-to-end latency also
depends on your network, selected voice, LLM and turn policy.

## Compatibility and maintenance

The example pins LiveKit Agents, OpenAI, and Silero to 1.8.9. PyAI verified a two-turn voice conversation with plugin 0.1.2 and LiveKit Agents 1.8.0 on Python 3.12 on November 12, 2026. The repository checks install the pinned example dependencies, exercise the streaming adapter, and load the example.

PyAI is operated by AtomsAI, Inc. The PyAI team maintains this plugin under the [Apache 2.0 license](LICENSE). [Released package](https://pypi.org/project/livekit-plugins-pyai/) · [Report an issue](https://github.com/atomsai/livekit-plugins-pyai/issues).
