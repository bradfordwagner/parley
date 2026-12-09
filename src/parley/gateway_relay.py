"""The one route from parleyd to an opt-in AI gateway (Compose service `gateway-relay`).

parleyd sits on an internal network with no route out. When PARLEY_GATEWAY_URL is set,
`parley start` adds this relay (same image, on the internal and egress networks) through
compose.override.yaml. It reaches exactly one host and port, so a thread tool or a bug in
parleyd still can't reach anything else:

    --connect HOST:PORT        an HTTP CONNECT proxy on :3128 that only tunnels to HOST:PORT.
                               Used for an https gateway: TLS runs end to end between parleyd
                               and the gateway, so its certificate and hostname check as usual.
      --dial HOST:PORT         with --connect: open the tunnel to this address instead (an https
                               gateway on the Mac: CONNECT localhost:443, dial host.docker.internal).
    --tcp LISTEN HOST:PORT     a plain TCP relay from :LISTEN to HOST:PORT. Used for an http
                               gateway, and for one on the Mac itself (via host.docker.internal).
"""

from __future__ import annotations

import argparse
import asyncio
import sys

PROXY_PORT = 3128
MAX_HEAD = 8192


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            writer.close()
        except Exception:  # noqa: BLE001
            pass


async def _splice(a: tuple, b: tuple) -> None:
    await asyncio.gather(_pipe(a[0], b[1]), _pipe(b[0], a[1]))


def parse_connect(head: bytes) -> tuple[str, int] | None:
    """(host, port) from a CONNECT request head, or None for anything else."""
    try:
        line = head.split(b"\r\n", 1)[0].decode("ascii")
        method, target, version = line.split(" ")
        if method != "CONNECT" or not version.startswith("HTTP/1."):
            return None
        host, _, port = target.rpartition(":")
        return host.strip("[]").lower(), int(port)
    except (ValueError, UnicodeDecodeError):
        return None


def connect_handler(allowed: tuple[str, int], dial: tuple[str, int] | None = None):
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, ConnectionError):
            writer.close()
            return
        target = parse_connect(head[:MAX_HEAD])
        if target != allowed:
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            print(f"gateway-relay: refused {target or head[:60]!r}", flush=True)
            return
        try:
            up = await asyncio.wait_for(asyncio.open_connection(*(dial or allowed)), timeout=10)
        except (OSError, asyncio.TimeoutError):
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await writer.drain()
        await _splice((reader, writer), up)

    return handle


def tcp_handler(target: tuple[str, int]):
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            up = await asyncio.wait_for(asyncio.open_connection(*target), timeout=10)
        except (OSError, asyncio.TimeoutError):
            writer.close()
            return
        await _splice((reader, writer), up)

    return handle


def _hostport(raw: str) -> tuple[str, int]:
    host, _, port = raw.rpartition(":")
    if not host or not port.isdigit():
        raise argparse.ArgumentTypeError(f"expected HOST:PORT, got {raw!r}")
    return host.strip("[]").lower(), int(port)


async def serve(handler, port: int) -> None:
    server = await asyncio.start_server(handler, "0.0.0.0", port)
    async with server:
        await server.serve_forever()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="gateway-relay")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--connect", type=_hostport, metavar="HOST:PORT")
    g.add_argument("--tcp", nargs=2, metavar=("LISTEN", "HOST:PORT"))
    p.add_argument("--dial", type=_hostport, metavar="HOST:PORT")
    a = p.parse_args(argv)
    if a.dial and not a.connect:
        p.error("--dial only goes with --connect")
    if a.connect:
        via = f" (dialled at {a.dial[0]}:{a.dial[1]})" if a.dial else ""
        print(f"gateway-relay: CONNECT on :{PROXY_PORT}, only to {a.connect[0]}:{a.connect[1]}{via}", flush=True)
        asyncio.run(serve(connect_handler(a.connect, a.dial), PROXY_PORT))
    else:
        listen, target = int(a.tcp[0]), _hostport(a.tcp[1])
        print(f"gateway-relay: :{listen} -> {target[0]}:{target[1]}", flush=True)
        asyncio.run(serve(tcp_handler(target), listen))


if __name__ == "__main__":
    sys.exit(main())
