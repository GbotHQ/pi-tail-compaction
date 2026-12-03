# pi-tail-compaction

**Experimental.** Pi extension that folds completed workstreams into a handoff written by the model, keeping a token-bounded tail of recent messages verbatim.

## Install

```sh
pi install git:github.com/GbotHQ/pi-tail-compaction
```

Run `/reload` in an open session, or restart Pi.

## How it works

A workstream is a span of agent work. It ends when the model calls `begin_workstream` in the first assistant turn of the next one. At that transition:

- everything before that assistant turn is folded, including the workstream's user messages, except its first user message, which stays as the anchor
- the first folded assistant entry is replaced in place by the handoff
- the last `protectedTailTokens` (default 4,000) stay verbatim; the tail may begin mid-turn but never begins at a tool result
- the current workstream stays raw until the next transition

The live handoff log may use `handoffBudgetRatio` (default 50%) of the working context, which is the model's context window minus Pi's compaction reserve. `begin_workstream` is rejected when the new handoff would exceed that budget.

## Tools

- `begin_workstream({ handoff, files?, tests?, openIssues?, nextStep? })` — fold the previous workstream. It must be the only tool call in its turn.
- `consolidate_handoffs({ handoff })` — replace all live handoffs with one. Use it only when the budget rejects a fold; consolidation is lossy.
- `recall_workstream({ query, limit? })` — search folded history by substring. Returns entry IDs, fold IDs and snippets.
- `restore_workstream({ foldId })` — bring a folded span back verbatim. It undoes that fold's saving; consolidated folds cannot be restored.

## Commands

- `/tail-status` — tail size, working context, handoff budget, live handoffs, fold counts.
- `/workstream [focus]` — ask the model to call `begin_workstream` before continuing.

## Configuration

`~/.pi/agent/tail-compaction.json`, or `<cwd>/.pi/tail-compaction.json` in a trusted project:

```json
{
  "enabled": true,
  "protectedTailTokens": 4000,
  "handoffBudgetRatio": 0.5,
  "maxHandoffTokens": 32000,
  "workingContextTokens": 0,
  "workstreamReminderTokens": 200000,
  "debug": false
}
```

`workingContextTokens: 0` derives the working context from the model window minus Pi's compaction reserve. `maxHandoffTokens` caps a single handoff. `workstreamReminderTokens` adds a reminder every N tokens of the current raw workstream; `0` disables it. `logPath` sets the log file.

Env overrides: `TAIL_COMPACTION_ENABLED`, `TAIL_COMPACTION_TAIL_TOKENS`, `TAIL_COMPACTION_HANDOFF_BUDGET_RATIO`, `TAIL_COMPACTION_MAX_HANDOFF_TOKENS`, `TAIL_COMPACTION_WORKING_CONTEXT_TOKENS`, `TAIL_COMPACTION_WORKSTREAM_REMINDER_TOKENS`, `TAIL_COMPACTION_DEBUG`, `TAIL_COMPACTION_LOG`.

## Limits

- A handoff is written by the model. A detail it leaves out is lost unless `recall_workstream` finds it in raw history.
- Consolidation is lossy and cannot be restored.
- Folds are applied at the end of the turn that calls `begin_workstream`. If that turn is aborted, nothing is folded.
- The raw messages stay in the session file; only the context sent to the model changes.

## Tests

```sh
bun test
```

Built against Pi 1.8.0.
