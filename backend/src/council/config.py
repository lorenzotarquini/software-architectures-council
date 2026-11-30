from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, model_validator


class ProviderConfig(BaseModel):
    base_url: str
    api_key_env: str  # name of the env var holding the key, never the key itself


class AgentConfig(BaseModel):
    id: str
    provider: str
    model: str
    stance: str


class ChairConfig(BaseModel):
    provider: str
    model: str


class DebateConfig(BaseModel):
    max_rounds: int
    temperature: float


class CouncilConfig(BaseModel):
    providers: dict[str, ProviderConfig]
    agents: list[AgentConfig]
    chair: ChairConfig
    debate: DebateConfig

    @model_validator(mode="after")
    def check_providers_exist(self) -> "CouncilConfig":
        users = [(f"agent '{a.id}'", a.provider) for a in self.agents]
        users.append(("chair", self.chair.provider))
        for who, provider in users:
            if provider not in self.providers:
                known = ", ".join(self.providers)
                raise ValueError(f"{who} uses unknown provider '{provider}' (known: {known})")
        return self


def load_config(path: Path) -> CouncilConfig:
    load_dotenv()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return CouncilConfig.model_validate(data)
