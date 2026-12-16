"""Count the results an example sends as Insight metadata, by receiving it in Insight's place."""

from __future__ import annotations

import argparse
import collections
import json
import selectors
import socket
import time
from collections.abc import Callable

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
    """Return the result list of a message: objects, poses, or another list of records.

    A pose without keypoints is no result: superpoint-feature-extractor sends one for a frame in
    which it found no feature points.
    """
    data = message.get("data")
    if isinstance(data, dict) and isinstance(data.get("payload"), dict):
        data = data["payload"]
    if not isinstance(data, dict):
        return []
    for value in data.values():
        if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            return [item for item in value if item.get("keypoints") != []]
    return []


class Receiver:
    """Receives the video and metadata of `channels` streams on local ports."""

    def __init__(self, video_port: int, metadata_port: int, channels: int) -> None:
        self.messages: list[list[bytes]] = [[] for _ in range(channels)]
        self._assemblers = [Assembler() for _ in range(channels)]
        self._selector = selectors.DefaultSelector()
        for base, kind in ((video_port, "video"), (metadata_port, "metadata")):
            for channel in range(channels):
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
                sock.bind(("127.0.0.1", base + channel))
                sock.setblocking(False)
                self._selector.register(sock, selectors.EVENT_READ, (kind, channel))

    def receive(
        self, seconds: float, running: Callable[[], bool] = lambda: True, startup: float = 0
    ) -> None:
        """Receive until `seconds` after the first metadata, or until `running` returns False.

        The first metadata may take `startup` seconds, because an example loads its models first.
        """
        end = time.monotonic() + startup + seconds
        waiting = True
        while time.monotonic() < end and running():
            if waiting and any(self.messages):
                waiting = False
                end = time.monotonic() + seconds
            for key, _ in self._selector.select(0.5):
                kind, channel = key.data
                while True:
                    try:
                        datagram = key.fileobj.recv(65536)
                    except BlockingIOError:
                        break
                    if kind == "metadata" and (text := self._assemblers[channel].add(datagram)):
                        self.messages[channel].append(text)

    def close(self) -> None:
        for key in list(self._selector.get_map().values()):
            key.fileobj.close()
        self._selector.close()


def summarize(messages: list[bytes]) -> tuple[float, list[str]]:
    """The share of one channel's messages that hold results, and the lines that describe it.

    An example can send several message types. The share is that of the type with the most.
    """
    counts: dict[str, list[int]] = collections.defaultdict(list)
    labels: collections.Counter[str] = collections.Counter()
    for text in messages:
        try:
            message = json.loads(text)
        except ValueError:
            counts["not JSON"].append(0)
            continue
        found = results_of(message)
        counts[str(message.get("type"))].append(len(found))
        labels.update(str(item["label"]) for item in found if "label" in item)
    if not counts:
        return 0.0, ["no metadata"]
    share, lines = 0.0, []
    for kind, numbers in counts.items():
        filled = sum(1 for number in numbers if number)
        share = max(share, filled / len(numbers))
        average = sum(numbers) / len(numbers)
        lines.append(
            f"type={kind} messages={len(numbers)} with_results={filled} average={average:.2f}"
        )
    if labels:
        lines.append(f"labels {dict(labels.most_common(8))}")
    return share, lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-port", type=int, required=True, help="first video port")
    parser.add_argument("--metadata-port", type=int, required=True, help="first metadata port")
    parser.add_argument("--channels", type=int, default=1, help="number of streams")
    parser.add_argument("--seconds", type=float, default=40, help="how long to count (40)")
    parser.add_argument(
        "--startup", type=float, default=180, help="how long the first message may take (180)"
    )
    args = parser.parse_args()
    receiver = Receiver(args.video_port, args.metadata_port, args.channels)
    try:
        receiver.receive(args.seconds, startup=args.startup)
    finally:
        receiver.close()
    found = True
    for channel, messages in enumerate(receiver.messages):
        share, lines = summarize(messages)
        found &= share > 0
        print(f"channel {channel}: {share:.0%} of messages hold results")
        print("  " + "\n  ".join(lines))
    return 0 if found else 1


if __name__ == "__main__":
    raise SystemExit(main())
