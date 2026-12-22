# PyAI Hear speech-to-text plugin

Use PyAI Hear to transcribe a participant’s speech in a Python LiveKit agent. Hear streams interim and final transcripts as the participant speaks. You can also use the plugin’s `recognize()` method with a recorded audio buffer.

For a complete speech-to-speech model with tool calls, see [PyAI Omni](realtime.md).

## Install and authenticate

```sh
python -m pip install livekit-plugins-pyai==0.1.4
```

Create a [PyAI API key](https://console.pyai.com/) and set `PYAI_API_KEY` in the agent worker’s environment. Enable `hear:stream` for a live conversation and `hear:transcribe` for batch recognition. PyAI maintains the plugin and meters speech usage on your PyAI account.

## Use Hear in an agent

Set the `stt` argument when creating your `AgentSession`. You can keep your existing language model, speech synthesizer, and turn detection.

```python
from livekit.agents import AgentSession
from livekit.plugins import pyai

session = AgentSession(stt=pyai.STT())
```

Hear detects the language automatically. If you know the speaker’s language, pass a supported code such as `pyai.STT(language="en")`. The plugin resamples incoming audio to 16 kHz by default. [Supported languages](https://docs.pyai.com/reference/language-support)

## Try a conversation

The [Python voice agent example](https://github.com/atomsai/livekit-plugins-pyai/blob/main/demos/livekit_agent.py) uses Hear for transcription, OpenAI for replies, Silero for voice activity detection, and PyAI Speak for playback. To run it locally, use Python 3.12 and set `PYAI_API_KEY` and `OPENAI_API_KEY` in your shell. Enable `speak:synthesize` on the PyAI key for the spoken reply.

```sh
git clone --depth 1 https://github.com/atomsai/livekit-plugins-pyai.git
cd livekit-plugins-pyai/demos
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-livekit.txt
.venv/bin/python livekit_agent.py download-files
.venv/bin/python livekit_agent.py console
```

Select audio input in the console if prompted. Use headphones and ask a short question through your microphone. You should hear a spoken reply. To run the same agent in a LiveKit room, set `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET`, start the worker with `dev` in place of `console`, and connect a participant with a microphone. [Room setup guide](https://docs.pyai.com/guides/livekit-agents)
