"""Trace an agent loop with tools — then open the *Traces* page.

pip install "promptanalyzer[dashboard]" openai
export OPENAI_API_KEY=...
python examples/agents_example.py && promptanalyzer dashboard
"""

from __future__ import annotations

import json

from openai import OpenAI

from promptanalyzer import span, track

client = OpenAI()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


@span(kind="tool")
def get_weather(city: str) -> dict:
    return {"city": city, "temp_c": 21, "sky": "sunny"}


@track("weather-agent")
def agent(question: str) -> str:
    messages = [
        {"role": "system", "content": "You are a concise travel assistant."},
        {"role": "user", "content": question},
    ]
    for _ in range(5):  # each iteration is an LLM span; each tool run a tool span
        reply = client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=TOOLS)
        msg = reply.choices[0].message
        if not msg.tool_calls:
            return msg.content or ""
        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            result = get_weather(**json.loads(call.function.arguments))
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)}
            )
    return "gave up"


if __name__ == "__main__":
    print(agent("Should I pack an umbrella for Paris and Rome?"))
