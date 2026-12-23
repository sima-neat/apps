# Neat Apps

Each example teaches a customer the Neat flow: create the `Model`, build the graph, run it,
and send the results to Insight. Every rule here serves that reader.

Read [agents/rules.md](agents/rules.md) before any change. It holds where code goes, the
config keys, behavior, tests, publication, and where a lesson goes.

## Trees and readers

| Tree | Reader | Ships | It holds |
|---|---|---|---|
| `CONTRIBUTING.md` | people who add or change an example | never | the example layout, README contract, test registration, and commands |
| `agents/` | agents that maintain this repository | never | the rules, the coding style, repository skills in `agents/skills/`, and references in `agents/references/` |
| `skills/` | customers' agents | alone, through sima-cli | customer skills for building, tuning, containerizing, and running a Neat application. The builder's `references/core-api/` holds one page per Core API, with its options, defaults, pitfalls, and C++ and Python differences |

`skills/` stands alone for its reader: it links Core paths and public URLs, never `agents/` or
another file of this repository.

## Skills

Claude Code and Codex discover every skill through `.claude/skills/` and `.agents/skills/`,
which hold one link per skill folder and no copies. A new skill goes in its tree and gets a
link in both folders. A repository skill's name starts with `apps-` and a customer skill's
with `sima-`, because Claude Code lets a personal skill of the same name hide a project skill.
`tests/scripts/test_agent_skills.py` checks the links and names.

- Repository skills live in [`agents/skills/`](agents/skills/). Each one's description says
  when to use it.
- Customer skills, used here too:
  [`sima-application-builder`](skills/sima-application-builder/SKILL.md) to judge how an
  example uses inputs, graphs, runs, and options,
  [`sima-application-optimizer`](skills/sima-application-optimizer/SKILL.md) to judge copies,
  queues, buffers, and throughput,
  [`sima-application-containerizer`](skills/sima-application-containerizer/SKILL.md) to judge
  how an example is packaged and run in Docker on a DevKit, and
  [`sima-run-example`](skills/sima-run-example/SKILL.md) to run an example on a DevKit the way
  its README says. Here, read the builder's references to judge an example. Skip its install,
  plan, and confirmation.

## References

| When you | Read |
|---|---|
| write or review example code | [agents/coding-style.md](agents/coding-style.md) |
| place code, name config keys, register tests, package, or publish | [agents/rules.md](agents/rules.md) |
| write or check the wording of any text a person or agent reads | [agents/references/writing.md](agents/references/writing.md) |
| draw or review an example's graph topology | [`apps-draw-topology-image`](agents/skills/apps-draw-topology-image/SKILL.md), for the image the README, the Apps Portal, and pull request descriptions show |
| write or review an example README | [`apps-write-readme`](agents/skills/apps-write-readme/SKILL.md), for what each README section keeps and what it leaves out |
| use, set, or change a Core API in an example | its [Core API page](skills/sima-application-builder/references/core-api/), checked as [Skills and Core API pages](agents/rules.md#skills-and-core-api-pages) says |
| change `skills/`, or judge whether a change should | [Skills and Core API pages](agents/rules.md#skills-and-core-api-pages) |
| write or change a Core API page | [agents/references/core-api-pages.md](agents/references/core-api-pages.md) |
| change an example's layout, README, test registration, or build | [CONTRIBUTING.md](CONTRIBUTING.md) |
| build this checkout, or check which Core it needs | [`apps-build`](agents/skills/apps-build/SKILL.md) |
| run an example from this checkout on a DevKit, such as to verify a pull request | [`apps-run-example`](agents/skills/apps-run-example/SKILL.md) |
| have changed code, tests, configs, or docs, and need the tests that cover the change | [`apps-test`](agents/skills/apps-test/SKILL.md) |

## Keep these files true

Every piece of work, whether or not it ends in a pull request, leaves `AGENTS.md`, `agents/`,
and `skills/` true. It corrects each statement that Core source, a build, or a measurement on
a DevKit proves wrong, and writes each lesson where
[Skills and Core API pages](agents/rules.md#skills-and-core-api-pages) places it. When a statement
looks wrong and nothing proves it, report it to the user and leave the text.

This repository is public, and `skills/` ships to customers. Write only what a reader outside
SiMa could check: this repository, a public SiMa repository or documentation page, or a
measurement on a DevKit. A lesson never contains:

- a customer's name, application, data, or request
- runtime or compiler source that is not public, including its file paths and function names
- internal hosts, addresses, runners by name, credentials, or private links
- unreleased products, versions, or plans
- a person's name

When a lesson cannot be written without one of these, leave it out and tell the user.

## Code Review Rules

Every review, the automatic one included, follows
[`apps-review-pr`](agents/skills/apps-review-pr/SKILL.md) and opens with two verdicts:

1. **Shape:** whether the pull request follows [agents/coding-style.md](agents/coding-style.md)
   and [agents/rules.md](agents/rules.md), and whether the packaged customer workflow works as
   the README says.
2. **Rule, skill, and knowledge updates:** the text the change should add or correct in
   `agents/` or `skills/`, as
   [Skills and Core API pages](agents/rules.md#skills-and-core-api-pages) defines, or
   `Rule, skill, and knowledge updates: none` with the reason.

Report each of these as P1, because the next agent acts on the stale text:

- a pull request description without its `Rule, skill, and knowledge updates` section
- a statement in `AGENTS.md`, `agents/`, or `skills/` that the change makes wrong
- a lesson the change established that no file holds

Report one finding per root cause with the condition, the breakage, and its impact. Report
anything not run or observed as `not verified`.
