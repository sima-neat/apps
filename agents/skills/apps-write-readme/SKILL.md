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
   of a real run, the current README, the contract, the template, and the language rules. Read
   the [requirements](../../../skills/sima-run-example/references/requirements.md) of
   `sima-run-example` too. For each condition, limit, or API choice the customer needs, also read
   its Core API page.
   The other skills that this skill links are for the tasks they name: drawing the topology,
   describing the pull request, and reviewing it. List each key the customer edits, each
   input, each command, and each line and file the run produces. The step is done when every
   item on the list has a source in the config, the code, a real run, this repository, or a
   public SiMa repository or documentation page. A value that the template, the contract, or
   this skill shows as an example is not a source for this example. Neither is a value from
   another example's README. This holds for a catalog video name too.
2. **Mark each sentence.** For each sentence of the current README, decide to keep it, to
   rewrite it, to move it to the section that owns it, to replace it with a link to the file
   that owns the fact, or to delete it, as [Keep](#keep) and [Leave out](#leave-out) say.
   Rewrite a sentence whose fact is right and whose detail is wrong. The current README of this
   example is a source for a condition or a limit. When it is the only source, keep the
   condition and mark it `not verified` in the pull request. If none of the sources in step 1
   supports any other sentence, delete or replace it. For a sentence that holds a condition,
   such as a size limit or a codec, list each input type and mode it applies to. After step 3,
   check that the condition stands beside each of them, as **Measurements** in
   [Leave out](#leave-out) says. Before you delete a `Concept` sentence that holds a
   condition, move the condition to each of those modes. The step is done when each sentence
   has a mark and you can name the reader who would stop without it.
3. **Write the sections.** Start from the [template](../../../examples/TEMPLATE_README.md) and
   write the sections in the contract's order, with the additions in
   [Section notes](#section-notes). The step is done when each section from `Prerequisites` to
   `Expected Result` is one step the customer takes and `python3 scripts/validate_readmes.py`
   passes.
4. **Check the run inputs.** Compare the README with the config that the `Run` command reads,
   and find the config's input kind in the table of
   [requirements](../../../skills/sima-run-example/references/requirements.md#the-input-kind).
   The step is done when each input the config needs has a source in the README: the catalog
   video and its FPS for a stream, the folder under `assets/datasets/` that `input.source` or
   `io.input_dir` holds, how to find the camera for a camera input, every `Prepare` section
   that makes a file the run reads, and what `Expected Result` says to check. When no catalog
   video fits a stream, the README names the video to use instead. Take a catalog video's
   saved file name only from a live Insight catalog or from a catalog list the user gives,
   and choose it as
   [Choose a catalog video](../../../skills/sima-run-example/references/insight.md#choose-a-catalog-video)
   says. When you have neither, name no video. Write what the video needs instead, such as its
   codec, frame size, rate, and content, and say in the pull request or the handover message
   that no name was confirmed. For any other input kind, the README gives what the table of
   requirements asks for.
5. **Check the language.** Read every sentence against the
   [language rules](../../references/writing.md#language). The step is done when prose and
   tables outside code blocks and inline code hold no semicolon and no em dash, and each fact
   appears once. A condition beside each mode it applies to, as step 2 says, is not a repeat.
6. **Read it as the customer.** Run each command from the installed package as written. If you
   cannot run it, mark it `not verified` in the pull request. When there is no pull request,
   mark it in the review report, or in the message that hands over the draft. Delete each
   sentence whose removal changes nothing the customer does. After the last edit in steps 4 to
   6, run `python3 scripts/validate_readmes.py` again. If it reports an error, fix it in the
   changed README before you run the validator again. The step is done when every command ran
   or is marked, every sentence left has a reader who needs it, and the validator passes.

## Keep

- Keep every value, condition, exception, and failure the customer meets, with its fix. Put the
  fix in the section where the customer sets what causes it, as
  [Fixes beside a step](#section-notes) says.
- Keep every key the customer edits, with its value or the place the value comes from.
- Keep every `Prepare` section that makes a file or folder the run reads, such as a memory bank,
  with its commands as written, because `sima-run-example` runs each one.
- Keep the inputs and what `Expected Result` says to check, which `sima-run-example` reads, as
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
- **Debug and tuning options.** An option that exists only for debugging stays in its config
  comment. A customer may change a tuning key because of what the output shows, such as
  missing results or duplicate boxes. Keep that key as a `Configure` bullet that names the
  symptom first: "If `<symptom>`, lower or raise `<key>`." When you rewrite a README, keep each
  such hint, also one from a `Troubleshooting` section. For example, keep "If duplicate boxes
  remain on one face, lower `inference.nms_iou`." A tuning key with no symptom the customer
  can see stays in its config comment.
- **The config in prose.** A sentence that retells a key's shipped value names the key
  instead, because the example's config is the source of truth, as
  [Portal Metadata](../../../CONTRIBUTING.md#portal-metadata) says. When the customer sets that
  key, move the sentence to `Configure` as the key's bullet.
- **History.** A sentence about an earlier or a later release, a renamed folder, or a
  deprecated alias goes in the commit message or the pull request.
- **Measurements.** A measured figure, such as a frame rate, latency, or bitrate, goes in
  `Performance` when it helps the customer choose, as [Section notes](#section-notes) says.
  Otherwise it goes in the pull request description. In both places it comes with the DevKit,
  the Core release, the input that produced it, and the evidence that
  [`apps-review-pr`](../apps-review-pr/SKILL.md#evidence) asks of a performance claim.
  `Concept` explains why the example is efficient without figures. A hardware or protocol limit
  is a condition. It stands beside each input type or mode it applies to, once in each step
  where the customer meets it. When those modes share one step, write it once there and name
  each mode.
- **Test requirements.** A threshold that only the tests enforce stays in the tests.
- **Internals in `Concept`.** `Concept` keeps only what the customer sees or sets, and the
  Neat API choice that [Section notes](#section-notes) asks it to explain. Name that choice as
  its Core API page names it, such as `preprocess.kind = Image`, `ResizeMode::Crop`, or
  `NormalizePreset::ImageNet`. Say what it removes from the application code. Queue depths,
  buffer counts, pixel formats, channel order, interpolation, mean and scale values, other
  preprocessing constants, and the reason Core lacks a feature stay in the code. Do not write
  what Core does or does not do. Write what the application does.
- **Sections the contract does not list.** When you rewrite an existing README, handle each
  such section as the list below says, because the
  [contract](../../../CONTRIBUTING.md#readme-contract) says a rewritten README adds none:
  - `Troubleshooting`: each fix goes in the step where its failure happens, as
    [Fixes beside a step](#section-notes) says. Delete the rest.
  - `Source Files` and `Development From Source`: delete them, because
    [Installed Layout](../../../CONTRIBUTING.md#installed-layout) lists what the package holds.
    Before you delete a section, move each license and source of data it names, such as a
    dataset and its license, to the sentence that names that data.
  - `Prepare Insight` and `Prepare an RTSP source`: they become `Prepare the Input`. When the
    example only sends its output to Insight, name Insight in one `Prerequisites` line and its
    host and ports in `Configure`.
  - `Performance` in another place: move it after `Expected Result` and keep it as
    [Section notes](#section-notes) says, or move its figures to the pull request.
  - `Prepare the Memory Bank`, `Prepare the VLM`,
    `Prepare the Host Application`, `Output Metadata`, `API`, `Container Settings`, and
    `Use Your Own Model`: leave each as it is, under its name, and ask in the pull request
    description where it belongs.

## Section notes

These notes add to the contract and do not repeat it.

- Keep the template's fixed text as it is: the section headings, the `Install Apps` commands,
  and the other lines that
  [`validate_readmes.py`](../../../scripts/validate_readmes.py) checks, such as `APP_DIR`. Do
  not shorten them, merge them, or replace them with a link, because the validator and every
  other README depend on them. A change to that text starts in the template and the contract.
- Adapt the rest of the template to the example. Keep a "Set ..." line only when the shipped
  config still needs that edit, and delete a template line that the example does not need.
  Delete each template line that speaks to the writer, such as "Use this form when ...",
  "Use this form only when ...", "Replace `<model-file>` ...", and "Keep this section only
  when ...". Keep the fact such a line carries as a sentence for the customer. For example,
  write "The model package comes from the Model Zoo release below, which can differ from the
  installed platform version." When the README repeats a fact that the fixed text states,
  delete the README's copy.
- `Concept`: after the summary and the image, or one image per input mode, say in a few
  sentences what the application does with each input. For several input modes, say once what
  they share, then give each mode one short sentence. Do not list the steps of an algorithm,
  such as a tracker's. Say what the customer sees, such as when a track appears or gets a new
  ID, and the key that changes it. Then explain, from the image, a Neat
  API choice the reader can reuse and what it saves, such as one RTSP connection per camera
  that feeds both the detector and Insight. `Concept` owns what the application does, and
  other sections state only the conditions and the output that follow from it. Name each part
  as its topology image names it. Take each Core limit or condition the customer needs, such
  as a size limit, and what an API choice saves, from the API's page in
  `skills/sima-application-builder/references/core-api/` or from public Core source, never
  from the example's code, as
  [Where the facts come from](../../references/core-api-pages.md#where-the-facts-come-from)
  says.
- `Prepare the Model`: use the template's form for each source the models come from, the model
  browser or the Model Zoo, and delete a form that no model uses. Give ready commands for
  each model ID in the table, in one variant each: the variant its Role names, or the default
  model's variant. Write a full command block for each model, or one `for` loop over those
  models. Do not write "replace `<a>` with `<b>`" in place of a command. For each model ID in
  the table, give the full `model.path` value of the variant its command downloads. Write no
  placeholder in it. When the shipped `model.path` holds a placeholder, say here once which
  value to set, and write no `Configure` bullet for it.
  When the table names variants, such as `w8a8` or `w16a16`, explain each variant whose
  meaning a source gives, such as the model browser or a Core API page, in one sentence at
  its first use, as the [language rules](../../references/writing.md#language) ask. Give a
  variant that no source explains by its name alone, and say so in the pull request. For a
  direct artifact, an example's own installer, or a GenAI setup script, write that source's
  commands in its place. [Model Documentation](../../../CONTRIBUTING.md#model-documentation)
  lists the sources and what the section names.
- `Prepare the Input`: write it only when the run reads an input that must be prepared first,
  such as an RTSP stream from the Insight catalog, with the commands that prepare it. Other
  `Prepare` sections stay as **Sections the contract does not list** says.
- `Configure`: write one bullet per key the customer must set, such as a host, a URL, an input,
  or a placeholder in the config other than `model.path`. Name the inputs the contract asks
  for, and, for an example that sends to Insight, the host and ports that `sima-run-example`
  sets, as
  [The keys to set](../../../skills/sima-run-example/references/requirements.md#the-keys-to-set)
  says, even when their shipped value works. When a shipped value makes the run read the value
  elsewhere, such as 0 for a size read from the stream, say so. For an example with several
  input types, describe the shipped `input.type` in full, then write one bullet per other type,
  and one per format of a type, such as a USB camera in MJPEG or YUYV. Each bullet names only
  the keys it changes. A key the customer changes only under a condition gets its own bullet
  that names the condition first. Write each fix as its own bullet after the
  bullet of its key, with the condition first. A key that a `Prepare` section sets stays in
  that section, except an input that the contract asks `Configure` to name. That input gets
  its `Configure` bullet, which names the `Prepare` section its value comes from.
- `Expected Result`: in one to three sentences, say what success looks like: what each Insight
  channel shows, which files to check, by folder and file name pattern, or, for an example
  that prints its result, such as a transcript, what each result line on stdout holds. Quote
  such a line from the code, with a placeholder for each part that changes. Name the output
  folder by its key, not by its shipped value. Each sentence states one thing to check. When
  more than three remain, delete the ones the customer needs least, and do not join them into
  one sentence. Show no startup log. When every run prints a warning at startup that is
  normal, say so in one sentence.
  Say which output is normal, such as no result for one input. A line the run prints for a
  partial failure, such as dropped messages, is not success. Write it as a fix in the section
  where the customer sets what causes it, as [Fixes beside a step](#section-notes) says. When
  no source gives a fix, say what the line means and whether the run goes on. Base it on a
  real run. If no run checked it, mark it `not verified` in the pull request. A
  `Prepare` section says what its commands make, such as a file or a folder, in the same way.
- `Performance`: write it only when measured figures change what the customer chooses, such as
  a model variant, a stream count, or a codec. Leave it out when the example has one
  configuration, or when its rate only follows the input's rate. Each figure comes from a run
  on a DevKit. Name the DevKit, the Core release, the language, the input and its rate, how long
  the run lasted, and each setting that differs from the packaged config. Name only a released
  Core version. When the source of a figure does not name one, keep the figure and say so in the
  pull request. Give the figures in one table, with the conditions above it.
- Fixes beside a step: the README has no troubleshooting section. For each common mistake that
  stops the run, write its fix in the section where the customer sets what causes it. Write
  the condition first and then the fix. A missing or wrong model file goes in
  `Prepare the Model`, a key in `Configure`, and an input in `Prepare the Input`. Write a fix in
  `Run` only when the run command itself causes the mistake. Name the mistake by the error or
  warning that the example's code or the shared code in `support/` prints, or by the symptom
  the customer sees. Write no fix that only repeats the fix a message names, such as for
  `<key>: unknown value '<value>' (expected <values>)`, `<file> is missing <key>`, or
  `<key> must be <kind>, got '<value>'`. When the code adds the same prefix to every message,
  such as `[ERR] `, say so in one sentence and leave the prefix out of each quote. When only
  one language adds a prefix, or each language adds its own, name each language and its prefix
  in that sentence.
  Put the sentence in the first section that quotes a message, before the first quote. Copy
  the rest of each message from the code exactly as the code prints it, with a placeholder for
  each part that changes. When C++ and Python print different text, quote both. When only one
  language prints it, name that language. For an error that Core, Python, or the operating
  system prints, or a traceback, describe the condition, and quote text only from a real run.
  Keep such a quote from the current README only when you mark it `not verified`, as step 6
  says. Add no new one. In a review, mark such a quote that no run shows `not verified`.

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
  Good: delete it, or write "If `<symptom>`, `<fix>`." in the step where the symptom appears.
- **Internals in `Concept`.** Bad: "Neat has no decode option for this model, so the
  application decodes the output." Bad: "Neat subtracts the mean on the DSP." Good: "The
  application turns the output tensors into results." Good: "The application sets
  `preprocess.kind = Image`, so the images can have different sizes."
- **Joined clauses.** Bad: two clauses joined by a semicolon. Good: two sentences.
- **An empty table cell.** Bad: a cell that holds an em dash for "no value". Good: `none`.
- **A vague result.** Bad: "You should see detections in Insight." Good: "Insight channel `<n>`
  shows each stream with its detection boxes." For files, Good: "`output.dir` holds one
  `<image>_<model>.png` per input image." Bad: a startup log copied from the run.
- **A generic check.** Bad: "Check that the network works." Good, in `Prepare the Input`: "If
  the run prints
  `failed to probe RTSP frame size: <url>; set input.width and input.height`, check the URL
  from the DevKit. If the stream plays but does not report its size, set `input.width` and
  `input.height`."

## Writing

- In the README, write each paragraph and each list item on one line, as the template does.
- Write each command, in any section, so that `sima-run-example` can run it as written, with
  no placeholder. The sections that [Leave out](#leave-out) says to leave as they are keep their
  commands.
- Name each thing as the config, the code, and Insight name it, and keep that name in every
  section.
- Write about the example, not about this skill. Name the choice the application makes and
  what it allows, such as "The application sets `preprocess.kind = Image`, so the images can
  have different sizes." Never use this skill's terms, such as "The choice to reuse is ...".
