# Insight

How to find Insight, stream an example's input from it, check that the example's output
reaches it, and build the link the user opens. Insight serves an HTTPS API on its main port,
`9900` unless a port map says otherwise, with a self-signed certificate, so call it with
`curl -k`. `INSIGHT` below is the API base URL the agent can reach, such as
`https://127.0.0.1:9900`. These steps are for Insight Next, the single Go server that replaced
the Flask and viewer-server Insight.

**Contents**

- [Find Insight](#find-insight)
- [Ports the DevKit uses](#ports-the-devkit-uses)
- [Choose a catalog video](#choose-a-catalog-video)
- [Start the input stream](#start-the-input-stream)
- [Check the output](#check-the-output)
- [Read the metadata](#read-the-metadata)
- [The link to open](#the-link-to-open)

## Find Insight

Check these places in order, and use the first Insight that answers
`curl -k -s "${INSIGHT}/api/health"`, which says `"status": "ok"`:

1. **In the SDK.** When the agent runs in the SDK, call `https://127.0.0.1:9900/api/health`.
   If it does not answer, Insight is stopped. After the user approved the plan, start it
   with `insight-admin restart`. Trust the answer, not
   `insight.serviceState` of `neat --json`, because that field can read `Stopped` while
   Insight answers. The agent reaches it at `https://127.0.0.1:9900`. The DevKit
   reaches it at the SDK host's address and at the host ports of the SDK's port map, as the
   [ports table](#ports-the-devkit-uses) says. Take the address from `CONTAINER_HOST_IP` in
   `~/.devkit-sync.rc`, which DevKit Sync writes each time it pairs. Use the container's
   `NFS_SERVER_HOST_IP` only when that file sets none, because the container keeps the value
   it was created with after a pairing with another DevKit.
2. **On the DevKit.** Call `https://127.0.0.1:9900/api/health` on the DevKit, through
   `dk shell` from the SDK. Insight runs there when it answers. The example then reaches it
   at `127.0.0.1` and the default ports of the [ports table](#ports-the-devkit-uses), even
   when a port map is there: DevKit Sync copies the SDK's map to the DevKit, and Insight on the
   DevKit reads it, so the URLs it returns can carry the SDK's ports. If `neat --json` on the DevKit lists
   `components.insight.version` but nothing answers, Insight is installed and stopped. After
   the user approved the plan, start it in the background with
   `cd ~ || exit 1; setsid nohup ~/.simaai/neat-insight/venv/bin/neat-insight --port 9900 > /tmp/neat-insight.log 2>&1 < /dev/null &`,
   or with `neat-insight` from `PATH` when that file is missing. It answers after about 20
   seconds. Insight installs nothing at start: it needs `mkcert` for its certificate and
   `ffmpeg` with `ffprobe` for its sources, and its log (`/tmp/neat-insight.log` above) says
   which one is missing. Ask the user to run `sudo apt-get install -y mkcert ffmpeg` on the
   DevKit and restart Insight. Slot assignments survive a restart. Do not check `ffprobe` in the
   agent's own shell, because Insight's `PATH` can differ from it.
3. **In an SDK paired with the DevKit, seen from the DevKit.** When the agent runs on the
   DevKit, `~/.insight-config/neat-port-map.json` there means that an SDK copied its port map
   to it. Insight then runs in that SDK, and the user knows the SDK host's address.
4. **Elsewhere.** Ask the user for the Insight URL.

If no Insight exists, tell the user that `sima-cli neat install insight` installs it on the
DevKit, and ask before installing it.

## Ports the DevKit uses

| Port map entry | Default | The example uses it for |
|---|---|---|
| `rtsp.tcp.host` | TCP `8554` | the RTSP URL of a source slot, `rtsp://<host>:<port>/src<N>` |
| `videoUDP.hostStart` | UDP `9000` | `output.insight.video_port_base`. Channel `N` uses this port plus `N`. |
| `metadataUDP.hostStart` | UDP `9100` | `output.insight.metadata_port_base`. Channel `N` uses this port plus `N`. |
| `mainUI.host` | TCP `9900` | the API, the main page and the viewer page (`/viewer`) the user opens |

When Insight runs outside the SDK, the defaults apply. When it runs in the SDK, read the port
the DevKit uses from the entry in `~/.insight-config/neat-port-map.json`, because the SDK
publishes other ports when the defaults are taken. The file is in the SDK, and DevKit Sync
copies it to the same path on the DevKit.

Choose the first channel that no other program sends to:
`curl -k -s "${INSIGHT}/api/ingest/stats"` lists the channels that received data in the last
3 seconds, so a channel missing from it is idle now, not reserved. An example with several
streams sends stream `i` to channel `first + i`, so choose a first channel with enough free
channels after it. Set the two port keys to the base port plus the first channel.

In the SDK, also check that both `videoUDP` and `metadataUDP` publish every channel the run
needs: the last channel, `first + streams - 1`, plus `hostStart` must not pass the entry's
`hostEnd`. `insightVideoChannels` in the port map is the number of channels, 4 unless the SDK
was created with more, so a high-density profile can send to more channels than it publishes.
When the range is too small, stop and do not start the run. Tell the user that the Palette SDK
must be created again with more channels, up to 80, or that Insight can run outside the SDK.
The user runs `sima-cli sdk setup --devkit <DevKit address> --insight-video-channels <n>` on
the host PC, not in the SDK. It removes the SDK container and creates it again, and without
`--devkit` the new container is not paired with the DevKit.

## Choose a catalog video

The README names the catalog asset to use, by the file name that Insight saves it under. Use
it, and skip this section.

If the README names none, read the catalog with `curl -k -s "${INSIGHT}/api/catalog"`.
Its `sources` describe each scene, and its `assets` list each scene's encodings, with `path`,
`codec` (`h264`, `hevc`, or `mjpeg`), `width`, `height`, `fps`, and `profile`, such as
`1080p30`. Choose:

- the scene whose `title` and `description` best match what the example detects, as its
  `Concept` says, such as traffic for a vehicle detector or people for a pose estimator
- the asset in the codec the config's `input.codec` reads, where `hevc` is `h265`
- the `1080p30` profile, unless the README asks for another size or rate anywhere, such as in
  `Prerequisites` or a profile table
- for an example that runs several tasks on the same streams, a scene that serves all of them

A title can promise more than the video shows. `sj_walking_street` is mostly empty pavement,
and person, pose, and segmentation models find almost nothing in it. `sj_intersection` shows
vehicles and pedestrians on most frames, and `person_gym_workout` shows one person close up,
for poses, faces, and person masks.

An example with several streams can use one video on every stream only when its README lists
no videos. A README's list names one video per stream, in `input.source` order, and wins.

## Start the input stream

1. **Find the file.** `curl -k -s "${INSIGHT}/api/media"` lists the media library as a tree of
   folders, each file with its `path` and its `probe`. Insight saves a catalog asset as
   `catalog/<source_id>/<source_id>_<profile>_<fps>fps_<codec>.<container>`, such as
   `catalog/sj_intersection/sj_intersection_1080p30_30fps_h264.mp4`. If that file exists, use it
   and skip the import.
2. **Import the asset.** The import takes the asset's catalog `path`, not the saved file name.
   Find the asset in `curl -k -s "${INSIGHT}/api/catalog"`: its `source_id`, `profile`,
   `fps`, and `codec` are the parts of the saved file name. The import is a job. The call answers
   with the job and its `id`, and `/api/jobs/<id>/events` streams the job's JSON on each change
   until it ends, with `state` `done` and `result.path` the saved file, or `failed` and an
   `error`:

   ```bash
   curl -k -s -X POST -H 'Content-Type: application/json' \
     -d '{"path": "<catalog asset path>"}' "${INSIGHT}/api/catalog/imports"
   curl -k -sN "${INSIGHT}/api/jobs/<id>/events"
   ```

   When the README asks for a video of your own instead, such as a drone video, upload
   that file. A file the DevKit would stream badly is re-encoded first, as a job like the
   import, and the job's `result.path` is what was saved. Otherwise the upload answers `201`
   with the saved path:

   ```bash
   curl -k -s -F "file=@<video file>" "${INSIGHT}/api/media/uploads"
   ```

3. **Choose a source slot per stream.** Read the slots again now, not only when you made the
   plan, because another program may have taken one since. If a slot or channel of the plan
   is taken, use the next free one and tell the user. `curl -k -s "${INSIGHT}/api/slots"` lists the
   slots under `slots`, numbered from 1, with `n`, `kind`, `file`, `state`, `fps`, and `urls.rtsp`.
   Give each stream of the example
   its own slot with `kind` `none` and the `idle` state, even when the streams play the same
   file. When the README lists videos for the streams, give each stream the video the list
   names for it, in `input.source` order. Share a slot between entries only when the README or
   the config says that one URL may repeat: start one slot per different video, or one slot
   when the README lists none, and repeat its URL in the entries that play that video. With
   fewer free slots than videos, start as many of the list's videos as there are slots, repeat
   their URLs in list order, and tell the user which videos you left out. A stopped slot that
   you set up earlier, for this or another example, counts as free. When too few slots have
   `kind` `none`, the plan may name `idle` slots that already hold a file and ask the user for them.
   Write down their `file` and `fps` first, and assign both again after the run. Never use such
   a slot without the user's yes, and never one that is `live`, `starting`, `preparing`, or
   `external`, or that pulls a camera (`kind` `pull`).
4. **Assign and start.** Set `fps` to the FPS the README names. If the README names
   none, leave the key out, which streams the file at its own rate. Starting answers at once.
   When the FPS differs from the file's, the slot first encodes a rendition: its `state` is
   `preparing`, with a `job` whose progress is at `/api/jobs/<job>/events`. Read `/api/slots`
   until `state` is `live`, or `failed` with an `error`:

   ```bash
   curl -k -s -X PUT -H 'Content-Type: application/json' \
     -d '{"kind": "file", "file": "<file>", "fps": <fps>}' "${INSIGHT}/api/slots/<N>"
   curl -k -s -X POST "${INSIGHT}/api/slots/<N>/start"
   ```

5. **Read the URL.** Read the slot's `urls.rtsp` from `/api/slots`. It names the host the
   API was called on, and the port Insight listens on. Replace that host with the Insight host
   the DevKit reaches. Check the port against the [ports table](#ports-the-devkit-uses): in
   the SDK, it must be `rtsp.tcp.host` from the port map, and for Insight on the DevKit,
   `8554`. Replace it when it differs.

The slot's `state` must be `live`. For an example with several streams, repeat steps 4 and
5 once per slot. Keep the list of slots you started, because the report prints how
to stop them:

```bash
curl -k -s -X POST "${INSIGHT}/api/slots/<N>/stop"
```

A stopped slot keeps its file. If nobody will use it again, empty it with
`curl -k -s -X DELETE "${INSIGHT}/api/slots/<N>"`.

## Check the output

Read `curl -k -s "${INSIGHT}/api/ingest/stats"` twice, 3 to 5 seconds apart, while the example
runs. The counters add up over Insight's lifetime, including earlier runs on the same channel,
so judge each one by its rise between the two readings. For each channel the example sends to:

- `rtp.packets_received` rises. If it does not, the video does not reach Insight. Check
  `output.insight.host` and the video port against this page.
- `metadata.messages_received` rises, for an example that sends metadata.
- `media.codec` names the codec the channel carries (`H264`, `H265`, or `JPEG`). For H.264 and
  H.265, `media.seen_sps` is true and `media.idr_count` rises.
- `metadata.invalid_json` does not rise. `metadata.messages_forwarded` rises while a viewer shows
  the channel: when `messages_received` rises and `messages_forwarded` does not, the messages match
  no frame, which means their `timestamp` is not their frame's time in whole milliseconds on the
  video's RTP clock.

## Read the metadata

Insight counts the metadata messages and does not return their content. To see the results, receive
them in Insight's place in a short second run:

1. Stop the run. Copy its config to `check.yaml` in the same folder. In the copy, set
   `output.insight.host` to `127.0.0.1`, and the video and metadata ports to free ones, such as
   `19000` and `19100`. If the run saves frames, give the copy another folder.
2. On the DevKit, receive UDP on the metadata port of each stream, with a short Python script that
   ends by itself, for about 20 seconds after the first message, or for the whole video when you
   expect no results. Start it before the example, because the example loads its models first.
3. Run the example with `check.yaml`, and stop it when the script ends. Remove `check.yaml` and the
   script. If the user wants to watch, start the example again with its own config.

Each message is JSON. `type` names the kind, and `data` holds a list of results, such as
`objects`, `tracks`, `poses`, or `segments`, or the same list inside `data.payload`. An empty
list means that the frame gave no result, and so does a pose with empty `keypoints`. An entry can
have a `label`, a `confidence`, and a `bbox` of `[x, y, width, height]` in pixels of the video.

A large message arrives in several datagrams that start with the bytes `N` and `0x01`. Bytes 2 to 9
are the message number, byte 10 the index of the part, byte 11 the number of parts, and the JSON
text follows from byte 12. Join the parts of one message number in index order.

Report per stream how many messages held results, out of how many, and the labels.

## The link to open

Ask Insight for the viewer link of the channels the example sends to:

```bash
curl -k -s "${INSIGHT}/api/viewer-url?src=<first>,<first+1>,...,<first+n-1>"
```

List every channel the example sends to, one per stream: `n` is the number of
`input.source` entries, or 1 for a single USB or MIPI camera.

The `url` field holds the link to the viewer, `/viewer` on the main port. It names the host the
API was called on. Replace that host with one the user's browser reaches: in the SDK, the host of
`insight.webUiUrl` from `neat --json`. For Insight on the DevKit, use the address the user or
`dk status` gave for the DevKit, because the user's computer reached the DevKit there. For
Insight in an SDK that the agent reaches from the DevKit, use the SDK host's address the user
gave. If you have no such
address, print the link once per address that `hostname -I` lists. Also print the main page,
`https://<host>:<mainUI port>`, where the user can open the same channels.
