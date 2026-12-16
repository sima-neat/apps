# Configuration

## The config of a run

`configure.py <example> [--from <packaged config>] [--set KEY=VALUE]... [--add KEY=VALUE]...
[--delete KEY]...` writes `config.run.yaml` next to the packaged config, and the other scripts read it. The packaged config
stays unchanged. Each call starts from the packaged config again, so pass every key each time.

| Option | Meaning |
|---|---|
| `--from` | The packaged config to start from, such as `config-30x720p20fps.yaml`. Default: `config.yaml`. |
| `--set KEY=VALUE` | Sets one key. The key must exist in the packaged config, and the value must have its type. |
| `--add KEY=VALUE` | Adds a key the packaged config does not have. `examples/config-keys.yaml` must list it, unless it starts with `app.`. |
| `--delete KEY` | Deletes a key, or a section such as `input.rtsp`. |

- A nested key is dotted, such as `output.insight.host`. An entry of a list of mappings has an
  index, such as `model[0].path`.
- For a list, such as `input.source` of a multi-stream example, one value fills every entry. Pass
  `'[<url 1>, <url 2>]'` to set each entry or to change the number of streams.
- The call fails and writes nothing while a `<placeholder>` is left, and names each one.

Set the keys the README's `Configure` section names and the keys the user asked for, and no
others. `examples/config-keys.yaml` says what each key means.

## The input

**RTSP.** The README's `Prepare Insight` names the catalog video and the FPS:

```bash
$PY $S/stream_input.py start --video <catalog asset path> --fps <fps> --slots <streams>
```

It imports the video if Insight does not have it, streams it from free source slots, and prints
each slot with its RTSP URL and codec. It never takes a slot that holds a file. Set `input.source`
to the URL and `input.codec` to the codec. One slot serves every stream when the README says that
a URL may repeat. `stream_input.py stop <slot>...` stops the slots and frees them.

If the README names no catalog video, ask the user for a video or a URL. If the user gives an
RTSP URL, set it and start no slot.

**Images.** The packaged `input.source` names a folder of the bundle. For other images, set it to
a folder under `prebuilt-apps/`.

**Another input type.** The packaged config holds only the keys of one input type. For a camera or
an HTTP stream, set, add, and delete the keys that the README's `Configure` section names. For
example, for a USB camera in `single-stream-object-detector`:

```bash
$PY $S/configure.py single-stream-object-detector --delete input.codec --delete input.rtsp \
  --add input.usb.format=mjpeg --set input.type=usb --set input.source=<camera id> \
  --set input.width=1280 --set input.height=720 --set input.fps=30 \
  --set output.insight.host=<host>
```

## Insight

`stream_input.py` and `verify.py` call Insight at `https://127.0.0.1:9900`. Pass `--insight <url>`
when Insight runs elsewhere. The config needs the same Insight as the DevKit reaches it:

| Insight runs | `output.insight.host` | Ports |
|---|---|---|
| on the DevKit | `127.0.0.1` | the packaged ones |
| in the Palette SDK | the SDK host's address, `CONTAINER_HOST_IP` in `~/.devkit-sync.rc` | `~/.insight-config/neat-port-map.json` |
| on another host | that host's address | the packaged ones, unless the user names others |

In the SDK's port map, `videoUDP.hostStart` is `output.insight.video_port_base`,
`metadataUDP.hostStart` is `output.insight.metadata_port_base`, `rtsp.tcp.host` is the port of
the RTSP URL, and `mainUI.host` is the port of `--insight`. Replace the host in the printed RTSP
URL with the SDK host's address.

Stream `i` goes to Insight channel `i`. If another program uses channel 0, add the same number to
both port keys.

If Insight does not answer, report it. Installing or starting it needs the user's agreement.
