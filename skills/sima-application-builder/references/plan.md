# Plan

The plan records what the customer wants, what the agent found, what it will build, and what
the DevKit measured. It lives in `neat-plan.md` next to the application's source, one file
per application.

- One lead agent per application writes the plan. A subagent takes its task from the plan and
  returns its result to the lead agent, which writes it into the plan. A subagent never edits
  the plan.
- The customer confirms the plan before anything is built. A later change that the customer
  would notice, such as another model, a lower KPI, or another board, gets its own
  confirmation.
- The plan states the margin it keeps below the Model Browser's numbers and why, and the
  measurement on the DevKit decides.

## Sections

| Section | It holds |
|---|---|
| Goal | What the customer wants, in their words |
| Found | What the agent found without asking: the Core and platform versions, the DevKit, the inputs it could reach, and the existing code |
| KPIs | One row per KPI with its target and how the DevKit measures it, or "maximum performance" when the customer sets no target |
| Model | The chosen model and variant, its numbers and license from `scripts/model_numbers.py`, the margin and its reason, and the alternatives with their numbers |
| Design | The nearest example and what changes, the topology, and the Core stages the application uses instead of host code |
| Costs | What the design gives up, such as frames dropped under load or a pipeline that is harder to change, for the customer to accept |
| Review | The `sima-application-optimizer` skill's findings on the design, and what changed because of them |
| Confirmation | The customer's reply and its date. A later confirmation of a bigger change goes below it |
| Results | One row per KPI: the target, the measured value, the MLA clock, the SOM, the Core version, the input, whether the DevKit ran nothing else, and whether the KPI is met |

## Example

```markdown
# Plan: parking-lot car counter

## Goal
Count the cars that enter and leave a parking lot on 8 RTSP cameras, and show them live in
Insight.

## Found
Neat Core 0.6.2 on platform 3.0.1 (`neat --json`). A Modalix DevKit is reachable. The cameras
send H.264 at 1280x720 and 30 FPS (probed). The nearest example is
`tracking/multi-stream-tracker`.

## KPIs
| KPI | Target | Measured as |
|---|---|---|
| Frame rate | 8 streams at 30 FPS each | Results per stream over 60 s, after a 10 s warm-up |
| Count accuracy | Every car that enters or leaves is counted | Counts on a recorded 10-minute clip, compared with a hand count |

## Model
yolo26n w8a8: 1250.7 per s, 3.01 ms, 13.1 W, COCO mAP 0.380. The streams need 240 FPS, a
fifth of that rate. The margin is wide because 8 decoded streams share the model, and the
registry measured one still image. License: AGPL-3.0, redistribution restricted.
Alternative: yolo26m w8a8, 364.1 per s, COCO mAP 0.491. It leaves a third of its rate
spare.

## Design
Adapt `multi-stream-tracker`: 8 RTSP inputs and one shared yolo26n, with its NV12
preprocessing and YOLO26 box decoding. A line-crossing counter goes in `utils/`, and the
video goes to Insight without re-encoding.

## Costs
Under load, the link to the model keeps the newest frame of each stream, so a stream can skip
frames. The tracker then bridges the gap, and a car that crosses the line during it is
counted late.

## Review
No findings.

## Confirmation
"Yes, go ahead with yolo26n." (the customer, 8 Dec 2026)

## Results
| KPI | Target | Measured | MLA | SOM | Core | Input | DevKit free | Met |
|---|---|---|---|---|---|---|---|---|
```
