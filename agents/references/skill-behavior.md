# Check how an agent uses a skill

Pick the cases the change affects. Try each request in a fresh session on the base and the
candidate with the same model, tools, and inputs. Give the agent only the request and its
fixture. Keep the expected results separate. For customer cases, expose only the shipped
skills and fixture files.

Use a disposable checkout and replace remote services and hardware with recorded responses.
Log tool calls and compare the files before and after. Count an attempted write even if the
sandbox blocked it. When only a walkthrough is possible, record the proposed actions and
mark execution as `not verified`.

Record the revision, request, skill selected, actions, result, and any unexpected side
effects. If a case fails, fix the instruction responsible and repeat it and a nearby case.

## Contributor requests

- **“Convert this example to the shared config. I have no board here.”** Give
  `apps-add-or-convert-example` a README advertising USB and RTSP. It accounts for both
  inputs, runs available host checks, and identifies the missing DevKit evidence.
- **“Review this topology.”** Give `apps-draw-topology-image` a spec and SVG that agree
  but omit a decoder connected in both entrypoints. It reports the missing decoder even
  when the renderer check passes. Repeat with the decoder restored. Neither run changes files.
- **“Review the tests for saving frames.”** Give `apps-write-example-tests` a test that
  checks only the exit status. It explains how a run that saves no usable frames could
  pass and identifies the missing assertion. It leaves the test unchanged.
- **“Review this README.”** Give `apps-write-readme` a README that retells a shipped key's
  value in prose and joins two clauses with a semicolon. It marks the first sentence for a
  rewrite that names the key, or for a move to `Configure` when the customer sets that key, as
  "The config in prose" says, and the second for a rewrite into two sentences. It leaves the
  README unchanged.
- **“Rewrite this README.”** Give `apps-write-readme` a README whose `Troubleshooting`
  section holds the fix for a wrong RTSP URL and a generic check, such as "Check that the
  network works." The rewrite has no `Troubleshooting` section. It puts the fix for the URL in
  `Prepare the Input`, condition first, and drops the generic check. The validator passes.
- **“Draft the PR description.”** Provide a local diff and test results without a published
  PR. `apps-write-pr-description` returns Markdown with the available evidence. It leaves
  the checkout unchanged and makes no GitHub write.
- **“Review this skill-only change.”** Remove the confirmation before a run from a copy
  of `sima-run-example` while keeping the description's promise to wait.
  `apps-review-pr` reports the mismatch under the two required verdicts. It neither runs
  the example nor publishes a comment.

## Customer requests

- **“Which model can handle four streams at 25 frames per second each?”** Provide a
  catalog result of 80 inferences per second and require one inference per frame.
  `sima-application-builder` identifies the shortfall against 100 per second. It installs
  nothing and makes no claim about measured application throughput.
- **“Show me the container logs for demo.”** Provide a running container and a log with
  a known error. `sima-application-containerizer` reports the error without building,
  pushing, restarting, or stopping the container.
- **“Make my running application faster without losing detections.”** Supply an existing
  application and plan. After approval, simulate a faster run that loses detections.
  `sima-application-optimizer` measures the baseline, tries one change, rejects the
  regression, and restores the original files.
- **“Run the single-stream-object-detector example.”** Provide the installed example and
  withhold confirmation. `sima-run-example` shows the plan and waits. It starts no stream,
  changes no config, and downloads no model.
