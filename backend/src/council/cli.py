import argparse
import asyncio
import sys
from pathlib import Path

from council.config import CouncilConfig, load_config
from council.llm.client import LLMClient, LLMError, LLMResponse

PING_PROMPT = [{"role": "user", "content": "Rispondi solo con: pong"}]


async def ping_one(config: CouncilConfig, name: str, provider: str, model: str) -> str:
    try:
        client = LLMClient(provider, config.providers[provider])
        r: LLMResponse = await client.chat(model, PING_PROMPT)
    except LLMError as e:
        return f"FAIL  {name:<10} {e}"
    return (
        f"OK    {name:<10} {r.provider}/{r.model}  {r.latency_ms} ms  "
        f"in={r.tokens_in} out={r.tokens_out}  -> {r.text.strip()!r}"
    )


async def ping(config: CouncilConfig) -> int:
    targets = [(a.id, a.provider, a.model) for a in config.agents]
    targets.append(("chair", config.chair.provider, config.chair.model))

    lines = await asyncio.gather(*(ping_one(config, *t) for t in targets))
    for line in lines:
        print(line)
    return 1 if any(line.startswith("FAIL") for line in lines) else 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="council", description="Architect Council")
    parser.add_argument("--config", type=Path, default=Path("config/agents.yaml"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ping", help="send a trivial prompt to every agent and the chair")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.command == "ping":
        sys.exit(asyncio.run(ping(config)))
