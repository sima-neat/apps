---
name: apps-write-pr-description
description: Draft or update a sima-neat/apps pull request description. Use when opening a pull request, and after pushing commits that change what an existing description says.
---

# Write a Pull Request Description

Write it executive-first: a reviewer who reads only the Summary and Risk sections knows what
was done and what could break. Everything below them is evidence for those two sections. Write
it as [Writing](#writing) says, so the reviewer finds each point without reading the rest.

## Draft the description

For a draft, use existing evidence and return the Markdown. Mark missing evidence as
`not verified`. Leave the code and pull request unchanged. When another workflow asks for
the text, return it there for publication.

1. Read the linked issue, every commit, and the full diff. List each changed example and each
   changed shared file (`support/`, `build.sh`, CI, `skills/`, `agents/`).
2. Write the sections below in order. Leave a section out only where this skill says so.
3. For graph changes, follow [Topology image](#rules). If the branch is still local,
   mark the image pending until the commit is available on GitHub.
4. Group examples that share the same change. Include one result screenshot per example
   or group: the Insight view for a live example or the annotated output image for an offline
   one. Use the installed package or the branch build on a Modalix DevKit. For a draft, put
   `<!-- screenshot: <example> -->` where the image belongs. Before publication, capture
   missing images as part of the authorized validation and save them outside the repository.
   Ask the author to drag each image into place because GitHub's CLI cannot upload it.
5. Check every claim against the source or a command you ran. Remove what you cannot check, or
   mark it `not verified`.
6. Before requesting review, check the full diff against the base branch with
   `agents/skills/apps-review-pr/SKILL.md`. Return findings to the author for correction
   and record the verified outcome under Review outcome.

## Update an existing pull request

Only when the user requests publication, verify the target pull request and its current
head. Refresh any stale claims. Publish with `gh pr edit <number> --body-file <file>`,
then read the published body back and compare it with the intended text.

The step is done when a reviewer who reads only the description could explain what changed
and why, and every test and number in it traces to a file or a run.

## Sections

```markdown
## Summary

<Why: the problem, who has it, and the issue, in one or two sentences.>

<How: the approach in one or two sentences, naming the part that does the work.>

- **<Outcome>.** <One line per main result a reviewer must know.>

## Risk

- **<Risk>.** <Breaking changes, dependency or pin changes, code owner files, flaky or tight
  thresholds, and known issues, one line each, with what breaks and for whom.>

## What Changed

- <One line per change the Summary does not name, with the file or key it touches.>

### <example name>

<The example's topology image at the pushed commit, and at the base commit when the graph changed.>

- <One or two note lines per part or path worth attention.>

<!-- screenshot: <example name> -->

## Tests

| Test | Checks |
| --- | --- |
| `<file>` | <the behaviors it covers, in one short sentence> |

## Validation

- <Claim: venue, result. Host, SDK build, DevKit, and CI are separate lines.>
- Not verified: <what did not run, and why>.

## Review outcome

<One sentence on what the author's own review found and fixed, or `No findings`.>

## Rule, skill, and knowledge updates

<The rule, skill, and cheat sheet files changed and the lesson each teaches, as
`agents/rules.md` "Skills and cheat sheet" defines, or
`Rule, skill, and knowledge updates: none` with the reason.>

Refs #<issue>, #<issue>
```

## Rules

- **Summary** opens with why and how, then the outcomes. Why names the problem and who hits
  it. How names the approach, so the reviewer knows what to look for in the diff. Bad:
  "Refactored the config loader." Good: "Examples read keys with different names, so
  customers could not move a config between them. A shared key list in
  `examples/config-keys.yaml` now defines each key, and CI rejects any other."
- **Risk** comes before any detail and names every failure the change can cause or exposes,
  including test failures seen during validation. Write `Risk: none` only when nothing applies.
- **A change to `deps/manifest.json`** is the first Risk line and starts with
  `**Dependency change.**`. It names each changed entry with its value before and after, such
  as `neat-core.ref` or `platform-version`, and says that the change needs code owner
  approval, because every example builds and runs against these versions.
- **What Changed** adds only what the Summary leaves out. It names the user-visible effect first and the mechanism only when a reviewer
  needs it to judge correctness. Give before and after for a renamed key, argument, or output.
- **Topology image:** one per changed graph, the `topology.svg` that
  `agents/skills/apps-draw-topology-image` renders, embedded from the pushed commit:
  `![<example> graph topology](https://raw.githubusercontent.com/sima-neat/apps/<commit>/portal/assets/examples/<category>/<example>/topology.svg)`.
  Use the full commit SHA, so a later push does not change the description. When the change
  alters the graph, embed the base commit's image first as "Before", and name each part or
  link the change adds, changes, or removes in the note lines under the images. A pull
  request that changes no example's graph has no topology image.
  When several examples get the same change to the same part, they form a group. Show one
  image for it under `### <example name> and <N> more`, and list the others below it. A
  group member whose graph differs in a way the reviewer must judge gets its own image.
- **Tests** has one row per test file the pull request adds, changes, or relies on as
  evidence. "Checks" names the behaviors the file covers in one short sentence, such as
  "fetches one example, rejects unsafe destinations, and rolls back a failed swap". It lists
  no inputs, edge cases, or messages, because the test names hold them. Give a threshold only
  when the reviewer must judge it, such as "at least 27 detection messages per second".
- **Validation** has one line per claim the description makes. Each line starts with the
  claim in plain words, then the venue and the result: "The script fetches one example from a
  published bundle: host, published develop index, passed." Keep venues apart, because a host
  check is not board evidence. Name a commit only when it differs from the head. Leave out
  commands, output, and runs that prove nothing the description claims. Report measured
  numbers with the venue, the MLA clock, and the input that produced them, in one table.
- **Review outcome** names what the self-review changed, not that it ran. Bad: "Reviewed
  the diff." Good: "Moved the RTSP probe into `main` and removed an unused config key." Write
  `No findings` when the review changed nothing.
- Each list item and table row stays on one source line. No headings beyond the ones above.
- The last line names every linked issue as `Refs #<issue>`, or `Closes #<issue>` for an issue
  the merge finishes. PR sanitization fails a description without one, and a bare `(#770)`
  does not count.
- Omit AI attribution, private links, and customer information, and name no specific
  machine, as `agents/rules.md` "Documentation and publication" says. The repository is
  public.

## Writing

- **Keep only what the reviewer needs to judge the change:** what changed, what it gives the
  customer or the example, and what can break. History per commit, flakes on earlier commits,
  investigations of other issues, Core file and line numbers, and line counts stay in commit
  messages or issue comments.
- **State each fact once.** A fact in the Summary does not come back in What Changed or
  Validation.
- **Follow the [language rules](../../references/writing.md#language):** one name for each
  thing in every section, full sentences, the condition first, active voice,
  and the plain word.
- **Write each paragraph and list item on one line.** GitHub shows every line break in a pull
  request body, so text wrapped at a fixed width renders as short, ragged lines.
- **Before publishing, read it as the reviewer.** Delete each line whose removal would not
  change the review.
