# Roadmap

*The large pieces of work as a directed graph, not a queue. An edge A → B means A is done first, then B. Nodes
with no path between them are alternatives whose order is not decided yet, and need not be until one of them
is about to start. Prioritizing then means getting the structure right now, and linearizing one step at a
time (maintainer, 2026-10-09).*

*A solid edge is a gate: B cannot start, or would be wasted, without A. A dashed edge is a preference: the
order we intend, which can be revisited. Item-level detail lives in `TODO.md`, `TODO_DEFERRED.md` and the
briefs; `briefs/done/roadmap-overview-2026-10.md` is the dated inventory of all of it. This page names the
pieces and the order between them.*

```mermaid
flowchart TD
    CF["Corpus filter"]
    MCP["MCP client"]
    SKL["Agent skills"]
    T11["0.2.12: dehydration pass"]
    ANT["Anthropic-style backends<br/>(in 0.2.12, or 0.2.13 alone)"]
    VIS["Visualizer block<br/>(0.2.11)"]
    LABMCP["The lab's MCP server, v1 demo<br/>(by the end of 2026)"]
    LABINST["Lab installation"]
    HS["Hindsight"]
    DD["Drydock: unified DB, corpus scopes<br/>(0.3.0)"]
    INTEG["Visualizer ↔ Librarian integration"]
    USE["Usable by non-technical users"]
    SUB["Subagents"]
    MCPS["MCP server side in Librarian"]
    LIBF["Librarian features deferred from the dehydration pass"]
    JSAV["JavaScript avatar client"]
    DBSRV["Document database behind Raven-server"]
    IMGTOOL["Tool results that carry images"]

    CF -.-> MCP
    CF -.-> SKL
    MCP --> LABMCP
    SKL --> LABMCP
    MCP --> LABINST
    MCP -.-> T11
    T11 -.-> ANT
    ANT -.-> VIS
    T11 -.-> DD
    VIS -.-> DD
    DD --> INTEG
    MCP --> MCPS
    MCP -.-> LIBF
    DBSRV --> MCPS
```

`HS`, `USE`, `SUB`, `JSAV` and `IMGTOOL` have no edges yet: their place is open.

**The weighting, from 2026-11-26 (maintainer): high-quality engine components take priority over the GUI apps.**
Raven's strength is extensible infrastructure and engines. Of its apps, Librarian lags the open-source frontier by
months, LLM frontends being a field everyone is building in; the Visualizer is different, having no open-source
counterpart the maintainer knows of. Nor has Cherrypick, for its feature set; and xdot viewers exist, but the
maintainer knows of none besides Raven's and their own earlier XDottir with an animated GUI made for pair work.
Others are building their own frontends on Raven's engines (a coworker's
JavaScript client to Raven-avatar, running on the real Raven-server, among them). So an engine worth having, such
as `HybridIR`, is to be reachable from outside Librarian, and work that does that ranks above polishing an LLM
frontend.

**Near term, as listed 2026-11-26 (maintainer)**, not yet ordered among themselves: the document database behind
Raven-server; the official JavaScript avatar client; tool results that carry images; and what is open for 0.2.11
(the Visualizer's colouring by year, and the extended search; both done since). **Then, early in 2027, the database unification**
(the drydock, below).

**The rest of 2026, as decided 2026-10-19 (maintainer):** the *per-document pass → corpus filter* chain
first, being what blocks the AOKK researchers (the pass landed 2026-10-21, as `raven.librarian.sweep`); then the MCP client with agent skills, which the lab's
December demo blocks on; then everything else. **The linearization stops there on purpose**: build what
has to be built now, then look at the situation again. The edges below the MCP client are the earlier
preferences, kept as they were rather than re-decided. **The drydock may slip into 2027**, and that is
accepted.

## The nodes

- **Corpus filter** (`briefs/corpus-filter-brief.md`). **Next.** Built on the per-document pass
  (`raven.librarian.sweep`, landed 2026-10-21). It is what the AOKK numbers actually wait on, so the pass alone
  does not unblock the team: the chain is *corpus filter → AOKK numbers*. The study re-run is a day or two of unattended GPU time.
  The tool that drops the records the AOKK team's manual check rejected, possibly a `raven-siftbib`
  criterion (`briefs/done/yrityspaiva/README.md`), is in the same queue, waiting on the team's marked sheet.
- **0.2.12, the dehydration pass.** Planned as 0.2.11 until 2026-12-03, when 0.2.11 became the Visualizer block's
  release and everything gated on it moved on one release (maintainer). After the MCP client since 2026-10-19; until then it came first, as a
  clean starting state for the builds after it. Small items are welcome
  here on their own merit: closing many of them shortens the list quickly, and that is attention rent
  removed. Decided 2026-10-09 (maintainer):
  - **In**: what was deferred in the run-up to Yrityspäivä — versioning the chat datastore file, the
    backdrop onto `fit_cover`, the thumbnail grid's textures, the Librarian `gui` subpackage, the DPG glyph
    race; the distribution rename to `raven-lab` and the wheel audit, as small items; the Markdown renderer's
    done-signal; modernizing the system prompt (small); **the optional greeting**, whose PR impact is large
    — a canned greeting reads as 2023 — and whose cost is S–M now that its largest blocker went on
    2026-08-12. (The prompt viewer was here too; it moved to the start of the MCP build on 2026-10-19.)
  - **Deferred**: `chat_controller` without the ML stack; most of the Librarian features gated on the pass
    (attach from URL, sibling memory, batch indexing, prompt templating, the chat search on attachment
    filenames, context compaction, inline citations); the Markdown renderer's block rendering and LaTeX, an
    overhaul of days. **All of these come after the MCP client** (maintainer, 2026-10-09), and are unplaced
    beyond that. Later still: datastore browsing, colourblind-safe flashes, the streaming scrollbar,
    image-conversion consolidation, datastore scaling.
- **Anthropic-style backends.** Brand neutrality on the backend axis too. Guessed at a few days: L, where the
  drydock is XL. In 0.2.12 if it fits reasonably, otherwise a 0.2.13 holding nothing else.
- **Visualizer block, released as 0.2.11** (maintainer, 2026-12-03). Author search, time ranges for trend
  visualization, clustering improvements (brief 11 item 5), DOI per item. Some of it has waited about a year. **Before the drydock**, so that users have a
  useful version while the insides are overhauled.
  - **Not the Nomic switch**, which goes in during the drydock: image support is a new feature rather than an
    improvement to an existing one. It needs GUI design first — how image matches show in the annotation
    tooltip and in the info panel (brief 11 item 1).
- **MCP client** (`briefs/librarian-extension/done/04_librarian-mcp-client-brief.md`). **High value for its size**:
  it lets tools for the AI be installed as plugins (maintainer, 2026-10-09), which is why it goes ahead of
  the Librarian features deferred from the dehydration pass. Both transports, stdio (CLI) and HTTP, working before the
  lab's server specifically is worth worrying about.
  - **Test targets**: the MCP servers already configured for LM Studio, which Qwen has been tested with —
    open-meteo first, being fully nondestructive, then filesystem, shell and playwright. Configuration is in
    the maintainer's machine setup notes, in dotclaude.
  - **Per-tool enable toggles**, in `mcp.json` if LM Studio tolerates custom fields there, otherwise in a
    sidecar.
  - **No longer gated on Hindsight**: Hindsight was only the first planned test target.
  - **Open**: whether weather stays with open-meteo or becomes a built-in tool. Partly mooted by the
    per-tool toggles, which can hide the marine and climate endpoints open-meteo also exposes.
  - **The prompt viewer is not part of this build** (`TODO.md`, "Show the raw prompt"; maintainer,
    2026-11-10, reversing 2026-10-19): it is orthogonal to MCP, and can be postponed.
  - **Re-run the tool-call budget probe** once the MCP tools are in (`TODO.md`, "Tool-call budget").
  - **Measure what the tool specs cost in context**, rather than building compaction for it.
- **Agent skills** (`briefs/agent-skills-brief.md`, draft). **Part of the MCP build** (maintainer,
  2026-10-19): MCP supplies the tools, and skills tell Librarian how to use them, carrying the material that
  does not belong in a tool's docstring. The lab demo needs both.
- **The lab's MCP server.** Its v1 requirements were specced on campus on 2026-10-07; it returns text or
  JSON. Needs a fully functional demo, v1 at least, by the end of 2026, which is why the MCP client comes
  right after the corpus filter. Its endpoints are looked at once the client works. Its tools come with
  agent skills on Librarian's side.
  - **The plan** (maintainer, 2026-10-19): develop the client against open-meteo and possibly other public
    MCP servers; then get remote access to the lab's server and verify against it; then run the demo in the
    lab on a **standard Librarian instance**. The avatar-only mode and the sci-fi file objects are not
    prerequisites for the demo, only for the lab installation in the long term.
- **Lab installation.** Also gated on the avatar-only mode and the sci-fi file objects, and dates the
  `cu130` move (`briefs/design/lab-assistant-hci-sketch.md`).
- **Hindsight** (`briefs/librarian-extension/06_hindsight-standup-brief.md`). Wanted soon for testing and
  evaluation, and for the virtual-colleague track. Unplaced.
- **Drydock** (`briefs/13_corpus-scopes-and-unified-db-brief.md`), 0.3.0. Weeks at least. **Started once it
  blocks meaningful progress**, after the Visualizer block (0.2.11) and the dehydration pass (0.2.12). Whether it or Hindsight comes first
  is open; both have value.
- **Visualizer ↔ Librarian integration.** "Let's discuss these studies", "highlight in the Visualizer what
  you found". Needs the unified DB, hence the drydock.
- **Usable by non-technical users** (`TODO.md`, "Usable by non-technical users"). Visitors at Yrityspäivä
  wanted to try Raven and were not technical types (maintainer). Server autostart, settings dialogs, and a
  simpler installation — more important for practical value than the PyPI upload. Unplaced.
- **Subagents.** `librarian.agent` offered to the AI as a tool, its sessions viewable by opening a datastore
  other than the default (`TODO_DEFERRED.md`, "Librarian: open a chat datastore other than the configured
  default"). Two levels are likely enough — the main session plus workers, the tool not offered to a
  subagent — rather than a recursion limit. Part of the research group's multiagent goals.
- **MCP server side in Librarian.** The lab system's experiment-planning agent could consult Librarian's
  document database, and could draft reports that Librarian fetches over MCP. Multiagent too; not specced.
  - **First step done, 2026-11-25: `raven-mcp`** (`raven/tools/mcpserver.py`) serves web search, page fetch and
    the lorebook lookup to other frontends, as Librarian's own tools.
  - **It stays a separate app, not folded into Raven-server** (considered 2026-12-07). Besides Streamable
    HTTP it serves stdio, for a client that starts the server itself, which a long-running server cannot
    offer. With that app needed anyway, the present division of concerns stands (maintainer).
  - **The document database comes next, and it waits on the database moving behind Raven-server** (brief 13,
    *Where the database lives*). Opened from a second process, the index would be written by two processes at
    once; once the server owns it, `raven-mcp` can offer `search_documents` and `fetch_document` the way it
    offers the web tools (maintainer, 2026-11-25: "all the more reason to do that").
  - **The lorebook's tool is `raven-mcp`'s; the per-frontend hooks are grimoire's** (an Open WebUI filter, a
    Claude Code hook), those being frontend-specific. `--no-lorebook` keeps a frontend that has grimoire's tool
    from being handed it twice. Whether grimoire should keep a tool of its own, for users without Raven, is
    open; the maintainer leans yes (2026-11-25). Where Raven is installed, the preference is the other way
    round: offer `raven-mcp`'s tool, which is easier to keep current, and uninstall grimoire's from the frontend.
- **Document database behind Raven-server** (brief 13, *Where the database lives*). Raised to the near term on
  2026-11-26 (maintainer). It unlocks the database for clients other than Librarian: `raven-mcp` then offers
  document search the way it offers the web tools, the lab deployment is expected to reach the database over MCP,
  and several client apps can run at once, where today the index is opened by one process.
- **Tool results that carry images** (raised 2026-11-26, maintainer). A missing general capability that will
  likely matter more in the mid term, so worth building before it is needed constantly and the schedule is full:
  Qwen asked for it for web fetch, ComfyUI integration would use it, and the lab probably will (a "probably" the
  maintainer flags as YAGNI-shaped). Not specced.
- **JavaScript avatar client.** Raven-avatar in browser-based tools, including the JAMK team's: the video
  stream, lipsync, and the rest of the client side, as a library others drop in. Wanted "soon-ish"
  (maintainer, 2026-11-13), as a colleague's browser-based conversational tools with an avatar are about to be
  built. The reasoning is the maintainer's: one engineered, robust and composable client, so that no tool has
  to reimplement it ad hoc each time, which saves compute globally, is kinder to the AIs doing the coding, and
  leaves fewer bugs. The first piece is done: `raven/avatar/README.md` → *Lipsync: how the mouth follows the
  speech* (2026-11-13) documents the protocol a port follows. Not specced.
  - **On 2026-11-26 a coworker's JavaScript client to Raven-avatar existed** (built with an AI coding agent, a
    single-character advisor on the real Raven-server), so the protocol is proven portable. What the official
    client adds is the part too much to ask of every implementer, AI or not: **lipsync**, as a driver others
    drop in.
