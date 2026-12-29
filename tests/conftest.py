"""Fixtures for tests that need a host."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
import uvicorn
from hosts import Host, Remote


@pytest.fixture
def host(tmp_path: Path) -> Iterator[Host]:
    yield Host(tmp_path)


@pytest.fixture
async def remote(host: Host) -> AsyncIterator[Remote]:
    app = Remote(host)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_config=None, lifespan="off"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    app.url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/mcp"
    yield app
    server.should_exit = True
    with contextlib.suppress(asyncio.CancelledError):
        await task
    processes = list(app.sessions.values())
    for session in list(app.sessions):
        app.expire(session)
    for process in processes:
        await process.wait()
