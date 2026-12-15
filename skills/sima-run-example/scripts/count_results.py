"""Count the results an example sends as Insight metadata.

Listens on local UDP ports in place of Insight, so it needs ports that Insight does not use.
Standard library only, so it runs with the DevKit's own python3.
"""

from __future__ import annotations

import argparse
import collections
import json
import selectors
import socket
import time

# A message too large for one datagram is split: b"N", version 1, an 8-byte message number,
# the chunk index, and the chunk count, followed by that part of the JSON text.
CHUNK_MAGIC = b"N\x01"
CHUNK_HEADER = 12


class Assembler:
    """Join the chunks of split messages. Plain datagrams pass through."""

    def __init__(self) -> None:
        self.parts: dict[bytes, dict[int, bytes]] = {}

    def add(self, datagram: bytes) -> bytes | None:
        if not datagram.startswith(CHUNK_MAGIC) or len(datagram) < CHUNK_HEADER:
            return datagram
        number, index, total = datagram[2:10], datagram[10], datagram[11]
        chunks = self.parts.setdefault(number, {})
        chunks[index] = datagram[CHUNK_HEADER:]
        if len(chunks) < total:
            return None
        del self.parts[number]
        return b"".join(chunks[i] for i in sorted(chunks))


def results_of(message: dict) -> list[dict]:
    """Return the result list of a message: objects, poses, or another list of records."""
    data = message.get("data")
    if isinstance(data, dict) and isinstance(data.get("payload"), dict):
        data = data["payload"]
    if not isinstance(data, dict):
        return []
    for value in data.values():
        if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            return value
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-port", type=int, required=True, help="first video port")
    parser.add_argument("--metadata-port", type=int, required=True, help="first metadata port")
    parser.add_argument("--channels", type=int, default=1, help="number of streams")
    parser.add_argument("--seconds", type=float, default=40, help="how long to listen")
    args = parser.parse_args()

    selector = selectors.DefaultSelector()
    for base, kind in ((args.video_port, "video"), (args.metadata_port, "metadata")):
        for channel in range(args.channels):
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
            sock.bind(("127.0.0.1", base + channel))
            sock.setblocking(False)
            selector.register(sock, selectors.EVENT_READ, (kind, channel))

    assemblers = [Assembler() for _ in range(args.channels)]
    messages: list[list[bytes]] = [[] for _ in range(args.channels)]
    print(f"listening on {args.channels} channels for {args.seconds:g} s", flush=True)
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        for key, _ in selector.select(0.5):
            kind, channel = key.data
            while True:
                try:
                    datagram = key.fileobj.recv(65536)
                except BlockingIOError:
                    break
                if kind == "metadata" and (text := assemblers[channel].add(datagram)):
                    messages[channel].append(text)

    for channel, texts in enumerate(messages):
        kinds: dict[str, list[int]] = collections.defaultdict(list)
        labels: collections.Counter[str] = collections.Counter()
        for text in texts:
            try:
                message = json.loads(text)
            except ValueError:
                kinds["not JSON"].append(0)
                continue
            found = results_of(message)
            kinds[str(message.get("type"))].append(len(found))
            labels.update(str(item["label"]) for item in found if "label" in item)
        if not kinds:
            print(f"channel {channel}: no metadata")
        for kind, counts in kinds.items():
            filled = sum(1 for count in counts if count)
            print(
                f"channel {channel}: type={kind} messages={len(counts)} with_results={filled} "
                f"average={sum(counts) / len(counts):.2f}"
            )
        if labels:
            print(f"channel {channel}: labels {dict(labels.most_common(8))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
