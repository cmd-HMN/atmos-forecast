from __future__ import annotations

from typing import ClassVar, TypeVar

from common.exceptions import ConfigError
from model.core.base import BaseModel

TModel = TypeVar("TModel", bound=BaseModel)


class ModelRegistry:
    _registry: ClassVar[dict[str, type[BaseModel]]] = {}

    @classmethod
    def register(cls, model_cls: type[TModel]) -> type[TModel]:
        if not isinstance(model_cls, type) or not issubclass(model_cls, BaseModel):
            raise TypeError(
                f"Registered model must inherit BaseModel, got {model_cls!r}"
            )
        key = model_cls.registry_key()
        cls._registry[key] = model_cls
        return model_cls

    @classmethod
    def get(cls, key: str) -> type[BaseModel]:
        if key not in cls._registry:
            available = ", ".join(sorted(cls._registry))
            raise ConfigError(f"Unknown model '{key}'. Available models: [{available}]")
        return cls._registry[key]

    @classmethod
    def create(cls, key: str) -> BaseModel:
        return cls.get(key)()

    @classmethod
    def list_keys(cls, family: str | None = None) -> list[str]:
        if family is None or family == "all":
            return list(cls._registry.keys())
        return [key for key, m_cls in cls._registry.items() if m_cls.family == family]

    @classmethod
    def families(cls) -> list[str]:
        return sorted({m_cls.family for m_cls in cls._registry.values()})
