# Core API pages

`skills/sima-application-builder/references/core-api/` holds one page per Neat Core API that
applications use. A page covers C++ and Python: what the API does, each option with its
default, why you would change it, and the pitfalls. The pages ship to customers inside the
builder skill, and this repository's agents read the same pages.

A page does not replace the Core headers. When a page and Core disagree, Core is right and
the page needs a fix.

## Layout

| Folder | What it covers |
|---|---|
| `graph/` | `Graph`, `GraphOptions`, links between nodes, link policies, `Branch` and `Combine`, queues and overflow policies |
| `run/` | `Run`, `RunOptions`, run presets, push and pull, samples, tensors, tensor memory |
| `model/` | `Model`, model options, route options, preprocessing, box decoding, benchmarking |
| `inputs/` | The `Input` node, RTSP and HTTP inputs, cameras, decoding, caps, PCIe, color conversion |
| `outputs/` | The `Output` node, `VideoSender`, `MetadataSender`, GenAI, measuring |

The table "Open this file when" in `skills/sima-application-builder/SKILL.md` names every
page with the situation that calls for it. A new page gets a row there, and
`tests/scripts/test_customer_skills.py` fails without it.

## Where the facts come from

Read these in the Core repository, [sima-neat/core](https://github.com/sima-neat/core), at the
commit that `deps/manifest.json` names as `neat-core`:

- `include/` has the public C++ headers. They hold the C++ options and defaults.
- `python/src/module.cpp` has the Python bindings. They decide which options Python has and
  what Python calls them.
- `docs/develop-apps/` and `docs/reference/` have the Core documentation.

The examples show how the APIs are used. They do not show which options exist, because an
example sets only the options it needs. When Core changes an API, update its page.

## Rules for a page

- Follow [the template](core-api-page-template.md) and keep its section order. The skill
  prints a page's Pitfalls by the headings `## Pitfalls` and `## Used in`, so both stay.
- Keep the two lines under the title: the line that says the installed headers decide, and
  the contents list.
- Write for an application developer who has not read the Core source.
- Give every option a default and a reason to change it. A cell says `not available` when
  that language does not have the option.
- Take the C++ column from the header and the Python column from the bindings.
- Name the Python spelling whenever the rules in the skill's `choose-topology.md` ("Python
  spellings") do not predict it.
- Keep each code block to 10 lines or fewer.
- Name a shipped example for the complete flow as "`<example>` in the installed examples".
  A page links only files of its own skill and public URLs, because the skill ships alone.
- Do not document environment variables such as `SIMA_*`. They are internal Core switches,
  not supported API. Give the API-level fix instead.
