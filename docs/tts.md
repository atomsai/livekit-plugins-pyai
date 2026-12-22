# PyAI Speak text-to-speech plugin

Use PyAI Speak to give a Python LiveKit agent a voice. For each synthesis request, the plugin forwards mono PCM audio to LiveKit as it arrives. The default output sample rate is 24 kHz.

For a complete speech-to-speech model with tool calls, see [PyAI Omni](realtime.md).

## Install and authenticate

```sh
python -m pip install livekit-plugins-pyai==0.1.4
```

Create a [PyAI API key](https://console.pyai.com/) with the `speak:synthesize` scope and set `PYAI_API_KEY` in the agent worker’s environment. PyAI maintains the plugin and meters speech usage on your PyAI account.

## Use Speak in an agent

Set the `tts` argument when creating your `AgentSession`. Choose a streaming-capable voice ID from the PyAI voice catalog (`GET /v1/voices`).

```python
from livekit.agents import AgentSession
from livekit.plugins import pyai

session = AgentSession(tts=pyai.TTS(voice="stock_emma_en_gb"))
```

To speak a fixed line after the session starts, call `session.say("Welcome. How can I help?")`. In a conversational agent, Speak can also read the language model’s replies.

## Try a conversation

The [Python voice agent example](https://github.com/atomsai/livekit-plugins-pyai/blob/main/demos/livekit_agent.py) uses Speak for the greeting and replies, PyAI Hear for transcription, OpenAI for the language model, and Silero for voice activity detection. To run it locally, use Python 3.12 and set `PYAI_API_KEY` and `OPENAI_API_KEY` in your shell. Enable `hear:stream` on the PyAI key for microphone input.

```sh
git clone --depth 1 https://github.com/atomsai/livekit-plugins-pyai.git
cd livekit-plugins-pyai/demos
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-livekit.txt
.venv/bin/python livekit_agent.py download-files
.venv/bin/python livekit_agent.py console
```

Select audio input in the console if prompted and use headphones. You should hear a greeting, then a spoken reply when you ask a question. To use a LiveKit room, set `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET`, run the worker with `dev` in place of `console`, and connect a participant. [Room setup guide](https://docs.pyai.com/guides/livekit-agents)
