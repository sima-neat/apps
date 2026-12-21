# Insight

Insight streams the input video and shows the example's output:

- [Addresses and ports](#addresses-and-ports)
- [Stream a video](#stream-a-video)
- [Check that the output arrives](#check-that-the-output-arrives)
- [Read the metadata](#read-the-metadata)
- [Show it to the user](#show-it-to-the-user)

These calls use its HTTPS API,
which has a self-signed certificate:

```bash
INSIGHT=https://127.0.0.1:9900
post() { curl -k -sS -N -X POST -H 'Content-Type: application/json' -d "$2" "$INSIGHT$1"; }
curl -k -sS "$INSIGHT/api/envinfo"
```

If Insight does not answer, report it. Installing or starting it needs the user's agreement.

## Addresses and ports

| Insight runs | `output.insight.host` and the host in the RTSP URL | Ports |
|---|---|---|
| on the DevKit | `127.0.0.1` | the packaged ones |
| in the Palette SDK | the SDK host's address, `CONTAINER_HOST_IP` in `~/.devkit-sync.rc` | `~/.insight-config/neat-port-map.json` |
| on another host | that host's address | the packaged ones, unless the user names others |

In the SDK's port map, `videoUDP.hostStart` is `output.insight.video_port_base`,
`metadataUDP.hostStart` is `output.insight.metadata_port_base`, and `rtsp.tcp.host` is the port of
the RTSP URL.

## Stream a video

The README's `Prepare the Input`, or `Prepare Insight` in an older README, names the catalog video,
by the file name that Insight saves it under, and the FPS. If it names none, choose one whose
scene, size, and codec fit what the README asks for, and put it in the plan. The catalog lists
them:

```bash
curl -k -sS "$INSIGHT/api/media-catalog"
```

`sources` describe the scenes. `assets` hold each video's `path`, `codec`, `width`, `height`, and
`fps`. If no video fits, ask the user for one.

1. Find the file. Insight names an imported asset
   `catalog/<source_id>/<source_id>_<profile>_<fps>fps_<codec>.<container>`:

   ```bash
   curl -k -sS "$INSIGHT/api/mediasrc/videos"
   ```

   If the list does not have it, import it by the asset's catalog `path`, not by the saved file
   name. In `/api/media-catalog`, the asset's `source_id`, `profile`, `fps`, and `codec` are the
   parts of the saved file name. The answer ends with `Saved catalog asset to <file>`:

   ```bash
   post /api/import/media-catalog '{"path": "<catalog asset path>"}'
   ```

2. Choose a slot, one per stream:

   ```bash
   curl -k -sS "$INSIGHT/api/mediasrc"
   ```

   A slot is free when its `file` is empty and its `state` is `stopped`. Never take another one,
   because someone else may use it.

3. Start it. `fps` is the README's FPS, or `null` for the video's own:

   ```bash
   post /api/mediasrc/assign '{"index": <slot>, "file": "<file>", "transport": "rtsp", "fps": <fps>}'
   post /api/mediasrc/prepare '{"index": <slot>}'
   post /api/mediasrc/start '{"index": <slot>}'
   ```

   `prepare` can encode the video for minutes. It failed when its output holds `Error:`.

4. Read `/api/mediasrc` again. The slot's `state` must be `playing`. `urls.rtsp` is the RTSP URL,
   with the host you called. Replace that host and the port as the table above says. `codec` is
   the value for `input.codec`. The catalog spells `h265` as `hevc`.

For HTTP MJPEG, assign an MJPEG video with `"transport": "http"`, and read `urls.http_mjpeg`.

When the run is over, stop and clear only the slots you started:

```bash
post /api/mediasrc/stop '{"index": <slot>}'
post /api/mediasrc/assign '{"index": <slot>, "file": ""}'
```

## Check that the output arrives

Read the counters twice, about 5 seconds apart, while the example runs:

```bash
curl -k -sS "$INSIGHT/api/ingest/stats?all=1"
```

Take the entries of `channels` whose `channel` the example sends to:

| Field | What it tells |
|---|---|
| `rtp.packets_received` | Video arrives when it rises between the readings. An example with `output.video_enabled: false` sends none. |
| `metadata.messages_received` | Metadata arrives when it rises. It rises for empty results too. |
| `metadata.invalid_json` | Messages that Insight could not read. It must not rise. |

The counters add up over Insight's lifetime, so a high value alone proves nothing. An example
loads its models before it sends, which can take a minute or more. If a counter does not rise,
check that the example still runs, and read again.

## Read the metadata

Insight counts the metadata messages and does not return their content. When the example prints no
counts, receive the messages in Insight's place in a short second run:

1. Stop the example. Call `configure.py` again with the same options, and set
   `output.insight.host` to `127.0.0.1`, `output.insight.video_port_base` to `19000`, and
   `output.insight.metadata_port_base` to `19100`, or other free ports.
2. On the DevKit, receive UDP on the metadata port of each stream, with a short Python script that
   ends by itself, for about 20 seconds after the first message. Start it before the example,
   because the example loads its models first.
3. Start the example, and stop it when the script ends. Remove the script. If the user wants to
   watch, configure the example for Insight again and start it.

Each message is JSON. `type` names the kind, and `data` holds a list of results, such as
`objects`, `tracks`, `poses`, or `segments`, or the same list inside `data.payload`. An empty
list means that the frame gave no result, and so does a pose with empty `keypoints`. An entry can
have a `label`, a `confidence`, and a `bbox` of `[x, y, width, height]` in pixels of the video.

A large message arrives in several datagrams that start with the bytes `N` and `0x01`. Bytes 2 to 9
are the message number, byte 10 the index of the part, byte 11 the number of parts, and the JSON
text follows from byte 12. Join the parts of one message number in index order.

Report per stream how many messages held results, out of how many, and the labels.

## Show it to the user

```bash
curl -k -sS "$INSIGHT/api/viewer-url?src=<channel>,<channel>"
```

`url` is the viewer link, with the host you called. Replace `127.0.0.1` with the address the
user's browser reaches.

If the user sees no video or no results while the counters above rise, read
`$INSIGHT/api/egress/stats` with the viewer open. For the channel, `peer_count` is the number of
viewers. In `peers`, `connection_state` must be `connected`,
`browser.inbound_rtp.frames_decoded` rises when the browser shows video, and
`metadata.messages_sent` rises when the results reach it.
