"""PyAI (Hear, Speak and Omni) plugin for LiveKit Agents.

    from livekit.plugins import pyai

    session = AgentSession(
        stt=pyai.STT(),
        llm=llm,
        tts=pyai.TTS(voice="stock_emma_en_gb"),
        vad=vad,
    )
"""

from .realtime import RealtimeModel
from .stt import STT
from .tts import TTS
from .version import __version__

# Explicit, unambiguous aliases for when `STT`/`TTS` are too generic at a glance.
PyAISTT = STT
PyAITTS = TTS
Omni = RealtimeModel

__all__ = ["STT", "TTS", "PyAISTT", "PyAITTS", "RealtimeModel", "Omni", "__version__"]
