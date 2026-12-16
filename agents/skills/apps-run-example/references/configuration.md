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

**RTSP.** Set `input.source` to the slot's RTSP URL and `input.codec` to its codec, where Insight's
`hevc` is `h265`. [Insight](insight.md#stream-a-video) shows how to start the slot. One slot serves
every stream when the README says that a URL may repeat. If the user
gives an RTSP URL, set it and start no slot.

**Images.** The packaged `input.source` names a folder of the bundle. For other images, set it to
a folder under `staged-apps/`.

**Another input type.** The packaged config holds only the keys of one input type. For a camera or
an HTTP stream, set, add, and delete the keys that the README's `Configure` section names. For
example, for a USB camera in `single-stream-object-detector`:

```bash
$PY $S/configure.py single-stream-object-detector --delete input.codec --delete input.rtsp \
  --add input.usb.format=mjpeg --set input.type=usb --set input.source=<camera id> \
  --set input.width=1280 --set input.height=720 --set input.fps=30 \
  --set output.insight.host=<host>
```

## The output

`output.insight.host` is Insight's address as the DevKit reaches it, and
[Insight](insight.md#addresses-and-ports) lists it with the ports. Stream `i` goes to Insight
channel `i`. If another program uses channel 0, add the same number to
`output.insight.video_port_base` and `output.insight.metadata_port_base`.
