#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-copy asyncio HTTP/1.1 least-inflight reverse proxy for multi-die DP x TP2 serving.

Spawns R = len(backend_ports) independent TP2 vLLM-Omni backends (one per dual-die
Ascend 910C card) and forwards /v1/images/generations with strict least-inflight
routing and raw chunk streaming (no JSON re-parsing on 67 MB 4K PNG payloads).
"""

from __future__ import annotations

import argparse
import asyncio
import signal
import sys
import time
from dataclasses import dataclass


@dataclass
class BackendState:
    host: str
    port: int
    inflight: int = 0
    total: int = 0
    healthy: bool = False


class DPReverseProxy:
    def __init__(self, backends: list[tuple[str, int]], *, health_timeout: float = 3.0) -> None:
        self.backends = [BackendState(host=h, port=p) for h, p in backends]
        self.health_timeout = health_timeout
        self._rr_cursor = 0

    def _pick_backend(self) -> BackendState:
        healthy = [b for b in self.backends if b.healthy]
        pool = healthy if healthy else self.backends
        min_inflight = min(b.inflight for b in pool)
        candidates = [b for b in pool if b.inflight == min_inflight]
        chosen = candidates[self._rr_cursor % len(candidates)]
        self._rr_cursor += 1
        return chosen

    async def probe_health_once(self, backend: BackendState) -> bool:
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(backend.host, backend.port),
                timeout=self.health_timeout,
            )
            try:
                req = (
                    f"GET /health HTTP/1.1\r\n"
                    f"Host: {backend.host}:{backend.port}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii")
                writer.write(req)
                await writer.drain()
                status_line = await asyncio.wait_for(reader.readline(), timeout=self.health_timeout)
                ok = b" 200 " in status_line
                backend.healthy = ok
                return ok
            finally:
                writer.close()
                await writer.wait_closed()
        except Exception:
            backend.healthy = False
            return False

    async def health_loop(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            await asyncio.gather(*(self.probe_health_once(b) for b in self.backends))
            all_ok = all(b.healthy for b in self.backends)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=2.0 if all_ok else 0.5)
            except asyncio.TimeoutError:
                pass

    @staticmethod
    async def _send_simple(writer: asyncio.StreamWriter, status: str, body: bytes, ctype: str = "text/plain") -> None:
        resp = (
            f"HTTP/1.1 {status}\r\n"
            f"Content-Type: {ctype}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + body
        writer.write(resp)
        await writer.drain()

    @staticmethod
    async def _read_headers(reader: asyncio.StreamReader) -> tuple[bytes, bytes, dict[bytes, bytes]] | None:
        req_line = await reader.readline()
        if not req_line:
            return None
        header_lines: list[bytes] = []
        headers: dict[bytes, bytes] = {}
        while True:
            line = await reader.readline()
            if not line or line in (b"\r\n", b"\n"):
                break
            header_lines.append(line)
            if b":" in line:
                k, v = line.split(b":", 1)
                headers[k.strip().lower()] = v.strip()
        return req_line, b"".join(header_lines), headers

    @staticmethod
    async def _pipe_body(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        headers: dict[bytes, bytes],
        *,
        until_eof: bool = False,
    ) -> None:
        te = headers.get(b"transfer-encoding", b"").lower()
        if b"chunked" in te:
            while True:
                size_line = await reader.readline()
                if not size_line:
                    break
                writer.write(size_line)
                chunk_size = int(size_line.split(b";", 1)[0].strip(), 16)
                if chunk_size == 0:
                    while True:
                        trailer = await reader.readline()
                        writer.write(trailer)
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    await writer.drain()
                    break
                remaining = chunk_size + 2  # payload + CRLF
                while remaining > 0:
                    data = await reader.read(min(remaining, 262144))
                    if not data:
                        await writer.drain()
                        return
                    writer.write(data)
                    remaining -= len(data)
                await writer.drain()
            return

        cl_raw = headers.get(b"content-length")
        if cl_raw is not None:
            remaining = int(cl_raw)
            while remaining > 0:
                data = await reader.read(min(remaining, 262144))
                if not data:
                    break
                writer.write(data)
                remaining -= len(data)
            await writer.drain()
            return

        if until_eof:
            while True:
                data = await reader.read(262144)
                if not data:
                    break
                writer.write(data)
                await writer.drain()

    async def handle_client(self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
        try:
            parsed = await self._read_headers(client_reader)
            if parsed is None:
                return
            req_line, raw_headers, headers = parsed
            parts = req_line.decode("latin1").strip().split(" ")
            method = parts[0].upper() if parts else "GET"
            path = parts[1] if len(parts) > 1 else "/"

            if path == "/health" and method in ("GET", "HEAD"):
                await asyncio.gather(*(self.probe_health_once(b) for b in self.backends))
                if all(b.healthy for b in self.backends):
                    await self._send_simple(client_writer, "200 OK", b"")
                else:
                    ready = sum(1 for b in self.backends if b.healthy)
                    await self._send_simple(
                        client_writer,
                        "503 Service Unavailable",
                        f"backends ready {ready}/{len(self.backends)}\n".encode("ascii"),
                    )
                return

            backend = self._pick_backend()
            backend.inflight += 1
            backend.total += 1
            b_writer: asyncio.StreamWriter | None = None
            try:
                b_reader, b_writer = await asyncio.open_connection(backend.host, backend.port)
                # Force upstream Connection: close so each request cleanly finishes streaming without keep-alive framing drift.
                filtered_lines = []
                for line in raw_headers.splitlines(keepends=True):
                    low = line.split(b":", 1)[0].strip().lower()
                    if low in (b"connection", b"proxy-connection", b"keep-alive"):
                        continue
                    filtered_lines.append(line)
                filtered_lines.append(b"Connection: close\r\n\r\n")
                b_writer.write(req_line + b"".join(filtered_lines))
                await b_writer.drain()

                if method not in ("GET", "HEAD", "DELETE", "OPTIONS"):
                    await self._pipe_body(client_reader, b_writer, headers, until_eof=False)

                resp_parsed = await self._read_headers(b_reader)
                if resp_parsed is None:
                    await self._send_simple(client_writer, "502 Bad Gateway", b"empty backend response\n")
                    return
                resp_line, resp_raw_headers, resp_headers = resp_parsed
                resp_filtered = []
                for line in resp_raw_headers.splitlines(keepends=True):
                    low = line.split(b":", 1)[0].strip().lower()
                    if low in (b"connection", b"keep-alive"):
                        continue
                    resp_filtered.append(line)
                resp_filtered.append(b"Connection: close\r\n\r\n")
                client_writer.write(resp_line + b"".join(resp_filtered))
                await client_writer.drain()

                if method != "HEAD":
                    await self._pipe_body(b_reader, client_writer, resp_headers, until_eof=True)
            except Exception as exc:
                try:
                    await self._send_simple(client_writer, "502 Bad Gateway", f"proxy error: {exc}\n".encode("utf-8"))
                except Exception:
                    pass
            finally:
                backend.inflight -= 1
                if b_writer is not None:
                    b_writer.close()
                    try:
                        await b_writer.wait_closed()
                    except Exception:
                        pass
        finally:
            client_writer.close()
            try:
                await client_writer.wait_closed()
            except Exception:
                pass


async def _run_proxy(host: str, port: int, backends: list[tuple[str, int]]) -> None:
    proxy = DPReverseProxy(backends)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass
    server = await asyncio.start_server(proxy.handle_client, host=host, port=port, backlog=256)
    health_task = asyncio.create_task(proxy.health_loop(stop_event))
    print(
        f"[h3_dp_proxy] Listening on {host}:{port} -> "
        + ", ".join(f"{h}:{p}" for h, p in backends),
        flush=True,
    )
    try:
        await stop_event.wait()
    finally:
        health_task.cancel()
        server.close()
        await server.wait_closed()


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-copy least-inflight HTTP/1.1 DP proxy for vLLM-Omni.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--backends", required=True, help="Comma-separated host:port list, e.g. 127.0.0.1:18100,127.0.0.1:18101")
    args = parser.parse_args()
    backends: list[tuple[str, int]] = []
    for item in args.backends.split(","):
        item = item.strip()
        if not item:
            continue
        h, p = item.rsplit(":", 1)
        backends.append((h, int(p)))
    if not backends:
        raise SystemExit("At least one backend is required")
    asyncio.run(_run_proxy(args.host, args.port, backends))


if __name__ == "__main__":
    main()
