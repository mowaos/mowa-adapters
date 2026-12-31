"""CrewAI must neither phone home nor touch the user's files while its tests run."""

from __future__ import annotations

import os
import socket
import tempfile
from collections.abc import Iterator
from typing import Any

import pytest

# Before CrewAI is imported: it reads some of these then.
os.environ.update(
    CREWAI_DISABLE_TELEMETRY="true",
    CREWAI_TRACING_ENABLED="false",
    CREWAI_STORAGE_DIR=tempfile.mkdtemp(prefix="mowa-crewai-"),
    HOME=tempfile.mkdtemp(prefix="mowa-home-"),
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    asked: list[str] = []
    look_up = socket.getaddrinfo

    def local_only(host: Any, *more: Any, **options: Any) -> Any:
        if host not in ("127.0.0.1", "localhost"):
            if host != "pypi.org":  # a crew looks there for a newer CrewAI
                asked.append(str(host))
            raise socket.gaierror("these tests have no network")
        return look_up(host, *more, **options)

    monkeypatch.setattr(socket, "getaddrinfo", local_only)
    yield
    assert not asked
