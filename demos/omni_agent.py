"""Talk to PyAI Omni in LiveKit. Ask "What time does the office open?"."""

import asyncio
import json
import os

from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli, function_tool
from livekit.plugins import pyai


@function_tool()
async def lookup_office_hours() -> str:
    """Look up the demo office's opening time and closing time on weekdays."""
    return json.dumps({"opens": "9 a.m.", "closes": "5 p.m.", "days": "Monday to Friday"})


def office_agent() -> Agent:
    return Agent(
        instructions=(
            "You are the receptionist at a demo office. Keep replies short and conversational. "
            "Always call lookup_office_hours before answering questions about opening or closing "
            "times. Only report the returned hours. You cannot make appointments."
        ),
        tools=[lookup_office_hours],
    )


async def entrypoint(ctx: JobContext) -> None:
    model = pyai.RealtimeModel(
        voice=os.getenv("PYAI_VOICE"),
        greeting="Hi! Ask me when the office opens.",
        read_only_tools=["lookup_office_hours"],
    )
    session = AgentSession(llm=model)
    closed = asyncio.Event()

    @session.on("close")
    def on_close(event):
        closed.set()

    @session.on("function_tools_executed")
    def on_tools(event):
        for call in event.function_calls:
            print(f"LiveKit ran {call.name}", flush=True)

    try:
        await session.start(room=ctx.room, agent=office_agent())
        try:
            await asyncio.wait_for(closed.wait(), timeout=60)
        except asyncio.TimeoutError:
            pass
    finally:
        await session.aclose()
        await model.aclose()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
