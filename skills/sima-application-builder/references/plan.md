# Plan

The plan records what the customer wants, what the agent found, what it will build, and what
the DevKit measured. It lives in `neat-plan.md` in the application's folder, one file per
application. The customer confirms it before anything is built.

- One lead agent per application writes the plan. A subagent takes its task from the plan and
  returns its result to the lead agent, which writes it into the plan. A subagent never edits
  the plan.
- The plan states the margin it keeps below the Model Browser numbers and why. The
  measurement on the DevKit decides whether the KPI is met.
- Recommend a model that keeps the margin. If you offer one that does not, name the shortfall
  and say that it needs measuring on the DevKit.
- When the customer sets no target, the plan names the measure to maximize, such as the
  stream count at the input's frame rate. Results record the highest value measured.

## Sections

| Section | It holds |
|---|---|
| Goal | What the customer wants, in their words |
| Found | What the agent found without asking: the Core and platform versions and the DevKit. It also holds where Insight runs and with how many channels, the inputs the agent could reach, and the existing code |
| KPIs | One row per KPI with its target and how the DevKit measures it, or the measure to maximize |
| Model | The chosen model and variant, its numbers and license, the margin and its reason, and the alternatives with their numbers. The numbers come from `scripts/model_numbers.py`, or from `Model::benchmark(...)` on the DevKit for a model the Model Browser lacks |
| Design | The nearest example and what changes, the topology, and the Core stages the application uses instead of its own code. It also names the folder on the DevKit that the application runs from |
| Costs | What the design gives up, such as frames dropped under load or a pipeline that is harder to change, for the customer to accept |
| Review | The `sima-application-optimizer` skill's findings on the plan, and what changed because of them |
| Confirmation | The customer's reply and its date. A later confirmation of a bigger change goes below it |
| Results | One row per KPI with the target, the measured value, and whether it is met. Each row also names the MLA clock, the SoM, the Core version, the input, and whether the DevKit ran nothing else |

## Example

```markdown
# Plan: parking-lot car counter

## Goal
Count the cars that enter and leave a parking lot on 8 RTSP cameras, and show them live in
Insight.

## Found
The DevKit runs Neat Core 0.6.2 on platform 3.0.1, as `neat --json` reports, and it is
reachable over SSH. Insight runs in the Palette SDK on the host with 8 channels, as its port
map shows. The cameras send H.264 at 1280x720 and 30 FPS, as the probe shows.

## KPIs
| KPI | Target | Measured as |
|---|---|---|
| Frame rate | 8 streams at 30 FPS each | Inference results per stream over 60 s, after a 10 s warm-up |
| Count accuracy | Every car that enters or leaves is counted | Counts on a recorded 10-minute clip, compared with a hand count |

## Model
yolo26n w8a8 runs at 1250.7 FPS with 3.01 ms latency, 13.1 W estimated SoM power, and COCO mAP
0.380. The streams need 240 FPS, a fifth of that rate. The plan keeps at least half of that rate
spare, because 8 decoded streams share the model and the registry measured one still image. The
license is AGPL-3.0-only, and its redistribution is restricted.

The alternative, yolo26m w8a8, runs at 364.1 FPS with 4.98 ms latency, 13.2 W estimated SoM
power, and COCO mAP 0.491. Its license is AGPL-3.0-only too. It leaves a third of its rate
spare, less than the margin.

## Design
The nearest example is `tracking/multi-stream-tracker`. The application adapts it: 8 RTSP
inputs share one yolo26n, with its NV12 preprocessing and YOLO26 box decoding. A
line-crossing counter is added to the application. The video goes to Insight without
re-encoding. The application runs from `~/car-counter` on the DevKit.

## Costs
Under load, the link to the model keeps the newest frame of each stream, so a stream can skip
frames. The tracker then bridges the gap, and a car that crosses the line during it is
counted late.

## Review
The optimizer found nothing to change.

## Confirmation
"Yes, go ahead with yolo26n under AGPL-3.0-only." (the customer, 8 Dec 2026)

## Results
| KPI | Target | Measured | MLA | SoM | Core | Input | DevKit free | Met |
|---|---|---|---|---|---|---|---|---|
```
