---
name: apps-write-readme
description: Writes, rewrites, and reviews Neat example READMEs so a customer can follow each in one pass. Use when adding or converting an example, when a change alters what a README says, and when a README repeats text another file owns, lists flags or tuning options, or retells the config.
---

# Write an Example README

An example README has two readers. A customer installs the bundle and follows the README from
the install to a working run. The `sima-run-example` customer skill runs the example from the
README alone, as its [requirements](../../../skills/sima-run-example/references/requirements.md)
describe. The [README contract](../../../CONTRIBUTING.md#readme-contract) sets the sections and
their order, and the [language rules](../../references/writing.md#language) set how each
sentence reads. This skill decides what each section keeps and what it leaves out. Draw the
topology image with [`apps-draw-topology-image`](../apps-draw-topology-image/SKILL.md), describe
the pull request with [`apps-write-pr-description`](../apps-write-pr-description/SKILL.md), and
review it with [`apps-review-pr`](../apps-review-pr/SKILL.md).

## Review a README

Read the README against [Keep](#keep), [Leave out](#leave-out),
[Section notes](#section-notes), and the [language rules](../../references/writing.md#language).
For each sentence, name its mark, as step 2 below defines, and the rule behind it. Mark each
command and output line that no run checked as `not verified`. Stop after reporting the
findings. Leave the README unchanged.

## Write or rewrite a README

1. **Read what the README must state.** Read the example's config, its entrypoints, the output
   of a real run, the current README, and the contract. List each key the customer edits, each
   input, each command, and each line and file the run produces. The step is done when every
   item on the list has a source in the config, the code, a real run, this repository, or a
   public SiMa repository or documentation page.
2. **Mark each sentence.** For each sentence of the current README, decide to keep it, to
   rewrite it, to move it to the section that owns it, to replace it with a link to the file
   that owns the fact, or to delete it, as [Keep](#keep) and [Leave out](#leave-out) say.
   Rewrite a sentence whose fact is right and whose detail is wrong. If none of the sources in
   step 1 supports a sentence, delete or replace it. The step is done when each sentence has a
   mark and you can name the reader who would stop without it.
3. **Write the sections.** Start from the [template](../../../examples/TEMPLATE_README.md) and
   write the sections in the contract's order, with the additions in
   [Section notes](#section-notes). The step is done when each section from `Prerequisites` to
   `Run` is one step the customer takes and `python3 scripts/validate_readmes.py` passes.
4. **Check the run inputs.** Compare the README with the config that the `Run` command reads,
   and find the config's input kind in the table of
   [requirements](../../../skills/sima-run-example/references/requirements.md#the-input-kind).
   The step is done when each input the config needs has a source in the README: the catalog
   video and its FPS for a stream, the folder under `assets/datasets/` that `input.source` or
   `io.input_dir` holds, how to find the camera for a camera input, every `Prepare` section
   that makes a file the run reads, and the lines `Expected Result` shows. When no catalog
   video fits a stream, the README names the video to use instead. For any other input kind,
   the README gives what the table of requirements asks for.
5. **Check the language.** Read every sentence against the
   [language rules](../../references/writing.md#language). The step is done when prose and
   tables outside code blocks and inline code hold no semicolon and no em dash, and each fact
   appears once.
6. **Read it as the customer.** Run each command from the installed package as written. If you
   cannot run it, mark it `not verified` in the pull request, or in the review report when
   there is no pull request. Delete each sentence whose removal changes nothing the customer
   does. After the last edit in steps 4 to 6, run `python3 scripts/validate_readmes.py` again.
   If it reports an error, fix it in the changed README before you run the validator again.
   The step is done when every command ran or is marked, every sentence left has a reader who
   needs it, and the validator passes.

## Keep

- Keep every value, condition, exception, and failure the customer meets, with its fix.
- Keep every key the customer edits, with its value or the place the value comes from.
- Keep every `Prepare` section that makes a file or folder the run reads, such as a memory bank
  or a gallery, with its commands as written, because `sima-run-example` runs each one.
- Keep the inputs and the `Expected Result` lines that `sima-run-example` reads, as
  [its requirements](../../../skills/sima-run-example/references/requirements.md) say.
- Keep the first paragraph of `Concept` as the portal summary, which
  [`generate_catalog.py`](../../../scripts/generate_catalog.py) reads, as
  [Portal Metadata](../../../CONTRIBUTING.md#portal-metadata) says.
- Keep the image paths that start with `../../../portal/assets/examples/`, because
  [`package-apps.sh`](../../../scripts/ci/package-apps.sh) rewrites them to the built commit.

## Leave out

Each item names where its text goes instead.

- **Text another file owns.** A paragraph that repeats the root README, `support/README.md`,
  or another example's README becomes a link to that file. The fixed text that
  [Section notes](#section-notes) lists stays.
- **Flags a script sets.** Options that a launcher script or the installer passes, and that the
  customer never changes, stay in the script.
- **Debug and tuning options.** An option that exists for debugging or tuning stays in its
  config comment. A tuning step the customer needs goes in `Troubleshooting`, with the
  condition that calls for it.
- **The config in prose.** A sentence that retells a key's shipped value names the key
  instead, because the example's config is the source of truth, as
  [Portal Metadata](../../../CONTRIBUTING.md#portal-metadata) says.
- **History.** A sentence about an earlier or a later release, a renamed folder, or a
  deprecated alias goes in the commit message or the pull request.
- **Measurements outside `Performance`.** A measured figure, such as a frame rate, latency, or
  bitrate, goes in `Performance`, with the DevKit, the Core release, the input that produced
  it, and the evidence that [`apps-review-pr`](../apps-review-pr/SKILL.md#evidence) asks of a
  performance claim. A hardware or protocol limit is a condition, so it stays and appears once.
- **Test requirements.** A threshold that only the tests enforce stays in the tests.
- **Internals in `Concept`.** `Concept` keeps only what the customer sees or sets. Queue
  depths, buffer counts, pixel formats, preprocessing constants, and the reason Core lacks a
  feature stay in the code.

## Section notes

These notes add to the contract and do not repeat it.

- Keep the template's fixed text as it is: the section headings, the `Install Apps` commands,
  the `Development From Source` link, and the other lines that
  [`validate_readmes.py`](../../../scripts/validate_readmes.py) checks, such as `APP_DIR`. Do
  not shorten them, merge them, or replace them with a link, because the validator and every
  other README depend on them. A change to that text starts in the template and the contract.
- Adapt the rest of the template to the example. Keep a "Set ..." line only when the shipped
  config still needs that edit, and delete a template line that the example does not need.
  When the README repeats a fact that the fixed text states, delete the README's copy.
- `Concept`: after the summary and the image, or one image per input mode, say in a few
  sentences what the application does with each input. `Concept` owns what the application
  does, and other sections state only the conditions and the output that follow from it.
  Name each part as its topology image names it. A sentence about what Core does, such as
  whether a link drops frames, needs a source on the API's page in
  `skills/sima-application-builder/references/core-api/`, not in the example's code, as
  [Core API pages](../../references/core-api-pages.md) says.
- `Prepare the Model`: use the template's form for each source the models come from, the model
  browser or the Model Zoo, and delete a form that no model uses. For a direct artifact, an
  example's own installer, or a GenAI setup script, write that source's commands in its place.
  [Model Documentation](../../../CONTRIBUTING.md#model-documentation) lists the sources and
  what the section names.
- `Prepare` sections after the model: write one section for each thing the run reads, each
  with the commands that make it.
- `Configure`: write one bullet per key the customer must set, such as a host, a URL, an input,
  or a placeholder in the config. Name the inputs the contract asks for, and, for an example
  that sends to Insight, the host and ports that `sima-run-example` sets, as
  [The keys to set](../../../skills/sima-run-example/references/requirements.md#the-keys-to-set)
  says, even when their shipped value works. When a shipped value makes the run read the value
  elsewhere, such as 0 for a size read from the stream, say so. For an example with several
  input types, describe the shipped `input.type` in full, then write one bullet per other type
  that names only the keys it changes. A key the customer changes only under a condition goes
  in `Troubleshooting` with that condition. A key that a `Prepare` section sets stays in that
  section.
- `Expected Result`: copy the lines from a real run. Use placeholders for the values that depend
  on the customer's setup or config, such as hosts, ports, codecs, and frame sizes, and keep the
  values that the shipped input always gives. Say which output is normal, such as no result for
  one input. For files, name the folder and the file name pattern. The same rules hold for the
  lines a `Prepare` section shows.
- `Troubleshooting`: write one bullet per error or warning that the example's code or the
  shared code in `support/` can print and that the customer can cause or fix, and one per
  symptom the customer can see, with the condition first and then the fix. When the code adds
  the same prefix to every message, such as `[ERR] `, say so in one sentence and leave the
  prefix out of each quote. Copy the rest of each message from the code exactly as the code
  prints it, with a placeholder for each part that changes. When C++ and Python print
  different text, quote both. When only one language prints it, name that language. For an
  error that Core, Python, or the operating system prints, or a traceback, describe the
  condition, and quote text only from a real run. In a review, mark such a quote that no run
  shows `not verified`.
- `Source Files`: list only the example's own packaged files, as the template's bullets name
  them. When the example uses the shared helpers, add one bullet that links to
  `support/README.md` for them. When the example has C++ source, keep the template's sentence
  that the C++ source is an implementation reference. Otherwise delete it. Delete the sentence
  after it about what the package holds.

## Examples

- **A key retold in prose.** Bad: "The detector drops every box whose confidence is below the
  configured threshold of 0.5." Good: "`inference.min_score` sets the lowest score the
  example keeps."
- **Shipped values in `Configure`.** Bad: "`<key>` is `<value>` as shipped." for a key the
  customer never changes. Good: leave that key out. For an input the contract asks for, or an
  Insight host or port that `sima-run-example` sets, Good: "`<key>` holds `<shipped value>`.
  Set it to `<your value>` to use your own."
- **History.** Bad: "Earlier releases served this page from the example itself." Good: one
  sentence that says what the example does today.
- **Tuning in `Concept`.** Bad: "Each stage keeps two frames in flight to hold latency down."
  Good: delete it, or write "If `<symptom>`, `<fix>`." in `Troubleshooting`.
- **Joined clauses.** Bad: two clauses joined by a semicolon. Good: two sentences.
- **An empty table cell.** Bad: a cell that holds an em dash for "no value". Good: `none`.
- **A vague result.** Bad: "You should see detections in Insight." Good: the lines a real run
  printed, with placeholders for the values that change. For an example that sends its output
  to Insight, also say what each Insight channel shows.
- **A generic check.** Bad: "Check that the network works." Good: "If the run prints
  `failed to probe RTSP frame size: <url>; set input.width and input.height`, check the URL
  from the DevKit. If the stream plays but does not report its size, set `input.width` and
  `input.height`."

## Writing

- In the README, write each paragraph and each list item on one line, as the template does.
- Name each thing as the config, the code, and Insight name it, and keep that name in every
  section.
