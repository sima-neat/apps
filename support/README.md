# Shared Example Library

`support/` holds the helpers that more than one example uses, such as the config reader and the
RTSP probe. Python examples import it as `sima_examples`, and the C++ examples include it as
`sima_examples/<file>.h`.

The helpers may read and convert Neat data types, such as a `Tensor`, a `Sample`, or a
`PullStatus`. They never create a model, build a graph, or start a run. Each example's
`main.py` and `main.cpp` do that themselves, so you can read the whole Neat flow in one place.

## Where code goes

| Code | Place |
| --- | --- |
| Creating models, building and connecting the graph, running it, and closing it | The example's `src/python/main.py` and `src/cpp/main.cpp`, or each ROS 2 node's file |
| Logic only one example needs, such as RF-DETR's postprocessing or a tracker | That example's `src/python/utils/` and `src/cpp/utils/` |
| Logic two or more examples need | `support/python/sima_examples/` and `support/cpp/sima_examples/` |

Code moves from an example's `utils/` to `support/` when a second example needs it.

## Modules

A module in both columns has the same file name, function names, and behavior in each language.

| Module | What it does | Python | C++ |
| --- | --- | --- | --- |
| `config` | Reads `config.yaml` by dotted key, such as `input.rtsp.tcp`. A missing key or a value of the wrong type raises with the key's name. `choice(key, table)` returns the table entry the key's value names, and `lookup(key, value, table)` does the same for a value `main` derives. An unknown value raises with the key, the value, and the choices. `mapping_list(key)` reads a list of mappings, such as one `model` entry per stream, as one `Config` per entry. An entry's getters take a field, such as `string("path")`, and its errors name the entry, such as `<config> is missing model[1].path`. A key that is not a non-empty list of mappings raises with its name. `Config` stops when the example reads a key whose value is still a placeholder. The example calls nothing for it. The error lists the value read first, then every other placeholder in the file, each with its key, such as `input.source[1]`, then the file. A placeholder is lowercase letters, digits, or hyphens in angle brackets, such as `<model-path>`, also inside a longer value, so a real value such as a URL segment `<stream-1>` stops the run too. Comments are not read. A key the example does not read never stops it, though its placeholder is listed when another read stops the run. For the same config path, written without `./` or doubled slashes, Python and C++ print the same text. In C++, `string()` reads any scalar, so `id: 5` reads as `"5"`, while Python raises | `config.py` | `config.h` |
| `image_folder` | Helpers for the examples that read a folder of images and save annotated copies. `image_paths(folder)` lists the `.jpg`, `.jpeg`, `.png`, and `.bmp` files directly in it, in file-name order; a suffix matches in any case, such as `.PNG`, and subfolders are skipped; a missing folder, or one with no images, raises with the folder's path. `read_image(path)` reads a BGR image and raises with the path when OpenCV cannot read it. `output_name(image_path, suffix)` returns the annotated PNG's name, the image's stem then the suffix then `.png`, such as `street_detr.png`. `draw_detections(image, boxes, labels)` returns a copy of the image with each box, its label, and its score drawn in a per-class color. | `image_folder.py` | `image_folder.h` |
| `labels` | Reads a class-label file with one label per line | `labels.py` | `labels.h` |
| `rtsp_probe` | Reads an RTSP stream's frame size and frame rate before the graph is built, for each value the config leaves at 0 or below. `probe_rtsp_streams` reads every stream that shares one model and fails unless all have the same frame size | `rtsp_probe.py` | `rtsp_probe.h` |
| `stop_signals` | Sets a stop flag on Ctrl-C, SIGTERM, or a dropped ssh session (SIGHUP), so the pull loop ends and the run closes. A SIGHUP ignored at start, as under `nohup`, stays ignored. SIGINT and SIGTERM stop even a background job that a script started with them ignored | `stop_signals.py` | `stop_signals.h` |
| `anomaly_regions` | Turns an anomaly map into defect regions: the connected areas at or above a threshold, scaled from the map to the frame, best first, and builds the `segmentation` metadata message that Insight draws as outlines | `anomaly_regions.py` | `anomaly_regions.h` |
| `tracker` | Tracks each class separately with ByteTrack and assigns unique track IDs per stream. The multi-stream tracker and tracked-object describer use it. | `tracker.py` | `tracker.h` |
| `detection_egress` | Builds the metadata messages that Insight draws over the video: `serialize` the object-detection message, and `serialize_tracks` the tracking message, which carries each box's track ID. `track_entries` builds only the tracking message's `data.tracks` entries, for an application that sends its own message. Each box is clipped to the frame before its size is measured. In Python, both take an optional map from track ID to description. A described track's text follows its label as `label: description`, because Insight draws one line per box, and a track the map omits keeps its plain label. The map is Python only, because no C++ example has descriptions to pass. Both tracking examples call `serialize_tracks`, and the tracked-object describer passes the descriptions. `frame_metadata` copies a pulled sample's frame identity into either message. Insight pairs a message with its video frame by the frame's presentation time in `timestamp`, so the message carries no RTP timestamp. | `detection_egress.py` | `detection_egress.h` |
| `segmentation_egress` | Builds the `segments` entries of a segmentation message, which Insight draws as instance outlines, from the boxes and letterboxed mask grids that `decode_segmentation` returns. `segments(boxes, masks, labels, frame_w, frame_h)` maps each mask through the model's letterbox to its box, thresholds it at half of full scale, and traces its largest region as a polygon in frame pixels; a detection whose mask has no outline is left out. `decoded_segments` does the same for one `decode_segmentation` result. `data_json(key, entries)` builds the message's `data`, keeping the entries that fit 32 KB, highest confidence first, and returns how many it left out. Used by the single-stream instance segmenter, the multi-stream multi-model example, the MIPI multi-model example, and the ROS 2 perception-switchboard example | `segmentation_egress.py` | `segmentation_egress.h` |
| `pose_egress` | Builds the `poses` entries of a pose message, which Insight draws as skeletons, from the boxes and keypoints that `decode_pose` returns. `poses(boxes, keypoints)` rounds each box and its 17 keypoints to whole frame pixels and names the keypoints in COCO order, the names Insight joins. `decoded_poses` does the same for one `decode_pose` result. The multi-model examples build a pose message's `data` with `segmentation_egress`'s `data_json`. Used by the multi-stream pose estimator, the multi-stream multi-model example, and the MIPI multi-model example | `pose_egress.py` | `pose_egress.h` |
| `wav` | `read_wav(path)` reads a 16 kHz mono 16-bit PCM WAV file as float32 samples from -1 to 1, and raises with the path for any other file. `SAMPLE_RATE` is its rate, 16000. Python only, because no C++ example reads audio. Used by the live speech transcriber and the speech transcriber | `wav.py` | |
| `nms` | Greedy non-maximum suppression for the models whose boxes the host decodes. `keep_after_nms(boxes, scores, nms_iou, max_detections)` returns the indices of the boxes it keeps, highest score first, so an example picks each kept box's landmarks or other fields by the same index. The boxes are x1, y1, x2, y2 in one unit, pixels or normalized. Equal scores keep their input order. A box is dropped when its overlap with a kept box is above `nms_iou`, and the search stops once `max_detections` boxes are kept. `box_iou` gives the overlap, with no area for a box whose x2 or y2 is below its x1 or y1, and 0 for an empty union. Used by the face detector and the single-stream thermal face detector | `nms.py` | `nms.h` |
| `letterbox` | Where Neat's centered letterbox places a frame in a model input, for an example that maps boxes back to the frame or letterboxes images on the host. `letterbox(frame_width, frame_height, input_width, input_height)` returns a `Letterbox` with the scaled frame's `width` and `height`, its `pad_left` and `pad_top`, and the `scale_x` and `scale_y` from frame pixels to input pixels. The axis with the smaller scale fills the input, the other axis rounds up, computed in float32, and the left or top padding is half the free space, rounded down, as Neat Core 0.6.2 places a centered letterbox. A size of 0 or less raises. Used by the face detector | `letterbox.py` | `letterbox.h` |
| `nv12` | `nv12_planes(frame)` returns the Y and interleaved UV planes of a decoded NV12 tensor as strided NumPy views, read past the decoder's row padding. It refuses a frame that is not NV12. `nv12_to_rgb(frame)` and `nv12_to_bgr(frame)` convert such a frame to an RGB or a BGR image. Python only: C++ reads the planes with `Tensor::map_nv12_read()`, and `example_utils` converts a frame to BGR. Used by multi-stream BlazePose 3D, the tracked-object describer, and the ROS 2 detection-to-vlm and perception-switchboard examples | `nv12.py` | |
| `crop` | `crop_box(frame, box)` returns a box's pixels from an image array, with a margin of 8% of the box's size on each side, as far as the frame reaches. It returns None when either side of the crop is under 8 pixels, because a model reads nothing from it. Python only, because no C++ example crops an object for another model. Used by the tracked-object describer and the ROS 2 detection-to-vlm example | `crop.py` | |
| `ros_messages` | Fills and reads the messages the ROS 2 examples exchange, and imports no ROS package itself. `write_image(message, pixels, encoding)` fills a `sensor_msgs/Image` from an array with one copy and leaves its header to the caller. `bgr_pixels(message)` returns the pixels of a `bgr8` or `rgb8` image as BGR, without a copy for `bgr8` whose rows have no padding, and raises with the encoding's name for any other. `stamped_json(header, text)` puts a ROS header in front of a JSON object's own keys as `header`, without parsing the text. Python only, because no C++ example is a ROS 2 node. Used by the examples in `examples/ros2/` | `ros_messages.py` | |
| `pull_status` | Reads the status of one `Run::pull`: a sample arrived, or the pull timed out and the loop tries again. A closed output or a pull error throws with the reason | | `pull_status.h` |
| `example_utils` | Converts tensors to OpenCV images and float vectors, and other small C++ helpers. `nv12_to_bgr` converts a decoded NV12 frame to BGR from a view of its mapped planes, with no copy. `tensor_to_floats` copies a float32 tensor once into the returned vector | | `example_utils.h` |
| `obj_detection_utils` | Parses and draws bounding boxes from a box tensor | | `obj_detection_utils.h` |

Test helpers live in `support/cpp/sima_examples/testing/` for C++ and `tests/utils/` for
Python. C++ `write_e2e_config` writes an e2e config from the shipped one: its scalars, and
only the lists and lists of mappings the test passes, such as the `model` entries. C++ `MetadataJsonListener::read_ready` reads every datagram already queued on its ports, so a test that reads during the run keeps up with a message sent as several chunks. `validate_config_body` runs an example with `--validate-config-only`, so only the
examples that still read their config into an `AppConfig` use it. It goes away with the last
of them.

## Label files

`support/labels/` holds every class-label file the examples' configs name, one label per line
in the model's class-ID order, named for its class set. A config names one as
`model.labels: support/labels/coco80.txt`. That path starts at the working directory. The
working directory is the root of `prebuilt-apps/`, of the repository, or of a folder that
`scripts/get-example.sh` fetched. An example keeps no label file in its `src/common/`, even
when only its model uses those classes.
A language-label file is named for its speech model, `<model>_languages.txt`, and the example's
code that runs that model names it rather than a config, because the model decides which
languages it reads.

| File | Classes | Used by |
| --- | --- | --- |
| `coco80.txt` | The 80 COCO classes as IDs 0 to 79, as YOLO models score them | single-stream, multi-stream, high-density, PCIe high-density, multi-stream multi-model, MIPI multi-model, YOLO26, instance segmenter, tracker, tracked-object-describer, the ROS 2 examples |
| `coco91.txt` | The COCO class IDs 0 to 90, with `N/A` for the 11 IDs that name no class, as DETR and SSD models score them | DETR, RF-DETR, SSD-MobileNet, MIPI multi-model |
| `dota15.txt` | The 15 DOTA classes, as the OBB model scores them | multi-stream OBB |
| `face.txt` | One class, `face` | thermal face |
| `imagenet1k.txt` | The 1000 ImageNet-1k classes as IDs 0 to 999, as ImageNet classifiers score them | image classification explorer |
| `pcb6.txt` | The 6 PCB defect classes, in the order of the trained checkpoint | PCB defect |
| `nemotron_languages.txt` | The 128 slots of Nemotron 3.5 ASR Streaming's language input: a common language code per slot, such as `en` or `fr-CA`, `auto` on slot 101 to let the model detect the language, and `N/A` for the 44 slots no language uses. Nemotron reads it, and its class in the example names it | live speech transcriber |
| `whisper_languages.txt` | The 99 language codes of Whisper's tokenizer, such as `en` or `cy`, in token order, then `auto` to let the model detect the language. Whisper reads it, and the example's `main.py` names it | speech transcriber |

## Changing the library

A pull request that adds, removes, or changes a module, function, or behavior here updates
this page in the same pull request, and lists the change in its description under `Shared
library`. Each example that calls the changed function is updated in that pull request too.
A pull request that adds a label file, changes one, or points another example at one updates
the label table.

The C++ source ships in the installed package as reference. The packaged C++ executables are
already built with it.
