# Dataset sources

Every image and recording under `assets/datasets/` ships to customers in the Apps bundle. This file records
where each one came from and the license it is used under. Add a row here in the same pull
request that adds a file, and use only files whose license allows any use, commercial
included, such as CC BY or CC0. For a CC BY file, give its title when the author gave one, its author,
a link to its source, and a link to its license.

## `scenes/`

Everyday scenes for object detection, depth estimation, and classification. Each shows
at least one object of a COCO class, so every detector finds something in it.

The COCO images come unchanged from the [COCO 2017](https://cocodataset.org/) validation
set, which took them from Flickr. Each is licensed under
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) by its author, and still carried that license on its
Flickr page when it was added here.

| File | Title | Author | Source |
| --- | --- | --- | --- |
| `000000064084.jpg` | November 26th | slightly everything | [Flickr](https://www.flickr.com/photos/slightlyeverything/8219102302/) |
| `000000065350.jpg` | IMG_2006 | valdeklaur | [Flickr](https://www.flickr.com/photos/valdeklaur/4869131880/) |
| `000000132796.jpg` | Taking the Elephants out for a spin | Big EUG | [Flickr](https://www.flickr.com/photos/thewilliams/5382853203/) |
| `000000210273.jpg` | Wuhan \| Bussirong | toehk | [Flickr](https://www.flickr.com/photos/toehk/5336041838/) |
| `000000218424.jpg` | Zebra - Serengeti National Park safari - Tanzania, Africa | David Berkowitz | [Flickr](https://www.flickr.com/photos/davidberkowitz/5699138741/) |
| `000000249129.jpg` | for Nancy D | Muffet | [Flickr](https://www.flickr.com/photos/calliope/2113224886/) |
| `000000331075.jpg` | Beach Dog | sonstroem | [Flickr](https://www.flickr.com/photos/sonstroem/9178299324/) |
| `000000343218.jpg` | Tennis player at Port Jefferson | spyffe | [Flickr](https://www.flickr.com/photos/spyffe/2653643649/) |
| `000000401862.jpg` | Food Trucks at Work | stupid_systemus | [Flickr](https://www.flickr.com/photos/stupid_systemus/8698627837/) |
| `000000402992.jpg` | Cows | Reading Tom | [Flickr](https://www.flickr.com/photos/16801915@N06/5922506927/) |
| `000000524108.jpg` | BSA Gold Star | Dave_S. | [Flickr](https://www.flickr.com/photos/david_e_smith/7574728256/) |
| `000000538364.jpg` | Montreal Motorcycle Cop | xddorox | [Flickr](https://www.flickr.com/photos/bikeman04/7933423348/) |
| `000000541055.jpg` | Us on Ridge Between Peaks 8 and 7 | jatdoll | [Flickr](https://www.flickr.com/photos/12407269@N07/3465325303/) |
| `000000564133.jpg` | The herd approaches | ben.hollis | [Flickr](https://www.flickr.com/photos/dalangalma/8197453784/) |
| `000000566758.jpg` | Gomez Bus Line | pasa47 | [Flickr](https://www.flickr.com/photos/pasa/8369612010/) |
| `000000570756.jpg` | Valencia | Victoria Reay | [Flickr](https://www.flickr.com/photos/vkreay/2385648150/) |

## `goldfish/`

One goldfish, ImageNet class 1, that every classification model must name in the
classification e2e test.

| File | Title | Author | Source | License |
| --- | --- | --- | --- | --- |
| `goldfish.jpg` | Carassius auratus auratus (goldfish) 1 | James St. John | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Carassius_auratus_auratus_(goldfish)_1.jpg) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), scaled down to 640 px wide |

## `faces/`

People whose faces are clearly visible, for face detection and face recognition. Like the
scenes, they are unchanged COCO 2017 validation images under
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).

| File | Title | Author | Source |
| --- | --- | --- | --- |
| `000000172877.jpg` | Russell | russelljsmith | [Flickr](https://www.flickr.com/photos/russelljsmith/140251613/) |
| `000000199771.jpg` | DSC01812 | DC Central Kitchen | [Flickr](https://www.flickr.com/photos/dccentralkitchen/7115744429/) |
| `000000203389.jpg` | Kapayawi-libungan Barge | ReXan2011 | [Flickr](https://www.flickr.com/photos/rexan2011/5429775787/) |
| `000000240250.jpg` | Our favourite pizzas for #10anniversary #dinner! | coolinsights | [Flickr](https://www.flickr.com/photos/coolinsights/8171843756/) |
| `000000242946.jpg` | Bò 7 món | Incase. | [Flickr](https://www.flickr.com/photos/goincase/2650118269/) |
| `000000281759.jpg` | MCB-9214 | Tower Ten Photography | [Flickr](https://www.flickr.com/photos/mattbannister/9546010205/) |
| `000000363666.jpg` | Breakfast at The Westin | Meraj Chhaya | [Flickr](https://www.flickr.com/photos/merajchhaya/9178936197/) |
| `000000389812.jpg` | Banana man | Hanumann | [Flickr](https://www.flickr.com/photos/40883475@N00/5324496767/) |

## `pcb/`

Five sample boards for `pcb-defect-detector`, from the
[PCB defects detection](https://platform.ultralytics.com/muhammadrizwanmunawar/datasets/pcb-defects-detection)
dataset, which builds on the PKU-Market-PCB dataset of the
[Peking University Open Lab on Human Robot Interaction](https://robotics.pkusz.edu.cn/resources/datasetENG).
The Ultralytics page lists the dataset under
[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html). The laboratory's page states no license
for PKU-Market-PCB.

## `patchcore/`

Synthetic images generated for `patchcore-anomaly-detector`: a grey dotted surface, with drawn
scratches in `images/scratch_*.png`. They are part of this repository and licensed under its
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## `speech/`

English speech for the speech recognition examples.

| File | Title | Author | Source | License |
| --- | --- | --- | --- | --- |
| `sample.wav` | FLEURS | FLEURS authors (Google) | [FLEURS](https://huggingface.co/datasets/google/fleurs), English (en_us) test split | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), four recordings joined with 0.5 s of silence between them, each scaled to a peak of half full scale and converted to 16-bit PCM |
