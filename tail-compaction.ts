/**
 * Tail compaction — transition handoff model.
 *
 * A workstream is a span of agent work. It ends when the agent declares a
 * transition by calling `begin_workstream(handoff)` in the first assistant turn
 * of the next workstream.
 *
 * At that transition:
 *  - Cut before the assistant turn containing `begin_workstream`.
 *  - Keep a token-bounded protected tail verbatim (default 4k tokens, aligned
 *    to a message boundary, never starting at a tool result).
 *  - Fold the older part of the workstream, including its user messages.
 *  - Replace the first folded assistant entry with a handoff: a full state
 *    transfer, not just next steps. User instructions/constraints from the
 *    folded span and referents for preserved messages must be in the handoff.
 *  - The protected tail and all new messages stay after the handoff.
 *
 * The handoff log may use up to 50% of pi's working context budget (context
 * window minus pi's compaction reserve). There is no small absolute cap and no
 * turn/exchange-based tail. `consolidate_handoffs` folds all live handoffs into
 * one consolidated handoff; `begin_workstream` hard-rejects while the log is at the
 * budget.
 *
 * No `finish_workstream`, no task marker. The last workstream stays raw until
 * the next transition.
 */

import { appendFileSync, existsSync, readFileSync, renameSync, statSync } from "node:fs";
import { randomUUID } from "node:crypto";
import { join } from "node:path";
import {
	CONFIG_DIR_NAME,
	defineTool,
	estimateTokens,
	getAgentDir,
	type ExtensionAPI,
	type ExtensionContext,
	type SessionBoundaryDraft,
	type SessionEntry,
} from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

type Config = {
	enabled: boolean;
	protectedTailTokens: number;
	handoffBudgetRatio: number;
	maxHandoffTokens: number;
	workingContextTokens: number; // 0 = derive from pi settings
	workstreamReminderTokens: number; // 0 = disabled
	debug: boolean;
	logPath: string;
};

const DEFAULTS: Config = {
	enabled: true,
	protectedTailTokens: 4_000,
	handoffBudgetRatio: 0.5,
	maxHandoffTokens: 32_000,
	workingContextTokens: 0,
	workstreamReminderTokens: 200_000,
	debug: false,
	logPath: join(getAgentDir(), "tail-compaction.log"),
};

/** New config name, with the name used during development as a fallback. */
function configPath(dir: string): string {
	const primary = join(dir, "tail-compaction.json");
	if (existsSync(primary)) return primary;
	const legacy = join(dir, "tail-compaction-v2.json");
	return existsSync(legacy) ? legacy : primary;
}

const HANDOFF_TYPE = "tail-compaction-handoff";
const CONSOLIDATED_HANDOFF_TYPE = "tail-compaction-consolidated-handoff";
const CONSOLIDATED_TYPE = "tail-compaction-consolidated";
const RESTORED_TYPE = "tail-compaction-restored";
const REMINDER_TYPE = "tail-compaction-reminder";

let config: Config = { ...DEFAULTS };

function envBool(name: string, fallback: boolean): boolean {
	const value = process.env[name];
	if (value === undefined) return fallback;
	return !["0", "false", "off", "no"].includes(value.toLowerCase());
}

function envNumber(name: string, fallback: number): number {
	const value = process.env[name];
	if (value === undefined) return fallback;
	const parsed = Number(value);
	return Number.isFinite(parsed) ? parsed : fallback;
}

function readJson(path: string): Record<string, unknown> {
	try {
		if (!existsSync(path)) return {};
		const parsed = JSON.parse(readFileSync(path, "utf8"));
		return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
	} catch {
		return {};
	}
}

function mergeConfig(base: Config, raw: Record<string, unknown>): Config {
	const next = { ...base };
	const setNumber = (key: keyof Config) => {
		const value = raw[key as string];
		if (typeof value === "number" && Number.isFinite(value)) (next as any)[key] = value;
	};
	setNumber("protectedTailTokens");
	setNumber("handoffBudgetRatio");
	setNumber("maxHandoffTokens");
	setNumber("workingContextTokens");
	setNumber("workstreamReminderTokens");
	if (typeof raw.enabled === "boolean") next.enabled = raw.enabled;
	if (typeof raw.debug === "boolean") next.debug = raw.debug;
	if (typeof raw.logPath === "string" && raw.logPath.trim()) next.logPath = raw.logPath;
	next.protectedTailTokens = Math.max(0, next.protectedTailTokens);
	next.handoffBudgetRatio = Math.min(1, Math.max(0.05, next.handoffBudgetRatio));
	next.maxHandoffTokens = Math.max(1000, next.maxHandoffTokens);
	next.workingContextTokens = Math.max(0, next.workingContextTokens);
	next.workstreamReminderTokens = Math.max(0, next.workstreamReminderTokens);
	return next;
}

function applyEnv(base: Config): Config {
	// Route env through mergeConfig so it gets the same clamps as file config.
	return mergeConfig(base, {
		enabled: envBool("TAIL_COMPACTION_ENABLED", base.enabled),
		protectedTailTokens: envNumber("TAIL_COMPACTION_TAIL_TOKENS", base.protectedTailTokens),
		handoffBudgetRatio: envNumber("TAIL_COMPACTION_HANDOFF_BUDGET_RATIO", base.handoffBudgetRatio),
		maxHandoffTokens: envNumber("TAIL_COMPACTION_MAX_HANDOFF_TOKENS", base.maxHandoffTokens),
		workingContextTokens: envNumber("TAIL_COMPACTION_WORKING_CONTEXT_TOKENS", base.workingContextTokens),
		workstreamReminderTokens: envNumber("TAIL_COMPACTION_WORKSTREAM_REMINDER_TOKENS", base.workstreamReminderTokens),
		debug: envBool("TAIL_COMPACTION_DEBUG", base.debug),
		logPath: process.env.TAIL_COMPACTION_LOG ?? base.logPath,
	});
}

function loadGlobalConfig(): Config {
	return applyEnv(mergeConfig(DEFAULTS, readJson(configPath(getAgentDir()))));
}

// ---------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------

function rotateLog(): void {
	try {
		if (!existsSync(config.logPath)) return;
		if (statSync(config.logPath).size < 5 * 1024 * 1024) return;
		renameSync(config.logPath, `${config.logPath}.1`);
	} catch {
		// ignore
	}
}

function log(message: string): void {
	try {
		rotateLog();
		appendFileSync(config.logPath, `${new Date().toISOString()} ${message}\n`);
	} catch {
		// never break the agent
	}
}

function debug(message: string): void {
	if (config.debug) log(message);
}

// ---------------------------------------------------------------------------
// Entries and token estimates
// ---------------------------------------------------------------------------

function textOfContent(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	const parts: string[] = [];
	for (const block of content as any[]) {
		if (!block || typeof block !== "object") continue;
		if (block.type === "text" && typeof block.text === "string") parts.push(block.text);
		if (block.type === "thinking" && typeof block.thinking === "string") parts.push(block.thinking);
		if (block.type === "toolCall") parts.push(`${block.name}(${JSON.stringify(block.arguments ?? {})})`);
	}
	return parts.join("\n");
}

function textOfEntry(entry: SessionEntry): string {
	if (entry.type === "message") {
		const message: any = entry.message;
		return `${message.role ?? "message"}:\n${textOfContent(message.content)}`;
	}
	if (entry.type === "custom_message") return `custom_message:${entry.customType}\n${textOfContent(entry.content)}`;
	return "";
}

function textTokens(text: string): number {
	try {
		return estimateTokens({ role: "user", content: [{ type: "text", text }], timestamp: Date.now() } as any);
	} catch {
		return Math.ceil(text.length / 4);
	}
}

function isContextEntry(entry: SessionEntry): boolean {
	if (entry.type === "message") return entry.message.role !== "system";
	return entry.type === "custom_message";
}

function entryTokens(entry: SessionEntry): number {
	if (entry.type === "message") {
		try {
			return estimateTokens(entry.message);
		} catch {
			return textTokens(textOfEntry(entry));
		}
	}
	if (entry.type === "custom_message") return textTokens(textOfEntry(entry));
	return 0;
}

function messageOf(entry: SessionEntry): any | undefined {
	return entry.type === "message" ? (entry.message as any) : undefined;
}

function isUserMessage(entry: SessionEntry): boolean {
	return messageOf(entry)?.role === "user";
}

function isAssistantMessage(entry: SessionEntry): boolean {
	return messageOf(entry)?.role === "assistant";
}

function isToolResult(entry: SessionEntry): boolean {
	return messageOf(entry)?.role === "toolResult";
}

function toolCallBlocks(message: any): any[] {
	if (!Array.isArray(message?.content)) return [];
	return message.content.filter((block: any) => block?.type === "toolCall");
}

function isOnlyToolCallInLastAssistant(branch: SessionEntry[]): boolean {
	const last = [...branch].reverse().find(isAssistantMessage);
	return last ? toolCallBlocks(messageOf(last)).length === 1 : true;
}

function splitOpeningUser(range: SessionEntry[]): { anchor: SessionEntry | null; foldable: SessionEntry[] } {
	const context = range.filter(isContextEntry);
	if (context.length > 0 && isUserMessage(context[0])) {
		return { anchor: context[0], foldable: context.slice(1) };
	}
	return { anchor: null, foldable: context };
}

function hasCompaction(range: SessionEntry[]): boolean {
	return range.some((entry) => entry.type === "compaction");
}

function validateRange(range: SessionEntry[], pendingToolCallId?: string): { error?: string } {
	const callIds = new Set<string>();
	const resultIds = new Set<string>();
	for (const entry of range) {
		const message = messageOf(entry);
		if (!message) continue;
		if (message.role === "assistant") {
			for (const block of toolCallBlocks(message)) if (typeof block.id === "string") callIds.add(block.id);
		}
		if (message.role === "toolResult" && typeof message.toolCallId === "string") resultIds.add(message.toolCallId);
	}
	for (const id of resultIds) if (!callIds.has(id)) return { error: `tool result ${id} has no matching tool call in the range.` };
	for (const id of callIds) {
		if (id === pendingToolCallId) continue;
		if (!resultIds.has(id)) return { error: `tool call ${id} has no matching tool result in the range.` };
	}
	return {};
}

// ---------------------------------------------------------------------------
// Working context and handoff budget
// ---------------------------------------------------------------------------

function piReserveTokens(ctx: ExtensionContext): number {
	const global = readJson(join(getAgentDir(), "settings.json")) as any;
	const project = ctx.isProjectTrusted()
		? (readJson(join(ctx.cwd, CONFIG_DIR_NAME, "settings.json")) as any)
		: {};
	const reserve = project?.compaction?.reserveTokens ?? global?.compaction?.reserveTokens;
	return typeof reserve === "number" && Number.isFinite(reserve) ? reserve : 16_384;
}

function workingContextTokens(ctx: ExtensionContext): number {
	if (config.workingContextTokens > 0) return config.workingContextTokens;
	const window = ctx.model?.contextWindow ?? ctx.getContextUsage()?.contextWindow;
	// Fail closed: an unknown window must not produce a 1M-based budget.
	if (!window || window <= 0) return 10_000;
	return Math.max(10_000, window - piReserveTokens(ctx));
}

function handoffBudget(ctx: ExtensionContext): number {
	return Math.floor(workingContextTokens(ctx) * config.handoffBudgetRatio);
}

// ---------------------------------------------------------------------------
// Protected tail
// ---------------------------------------------------------------------------

/**
 * Walk backward from the cut accumulating context tokens until the budget is
 * reached. The tail may begin mid-turn; it may not begin at a tool result.
 * If the boundary lands on a tool result, move backward to include the
 * matching assistant tool call (soft overshoot) so the pair stays intact.
 */
function computeTailStart(
	entries: SessionEntry[],
	cutIndex: number,
	tokenBudget: number,
	tokenOf: (entry: SessionEntry) => number = entryTokens,
): number {
	let accumulated = 0;
	let i = cutIndex - 1;
	while (i >= 0) {
		const entry = entries[i];
		if (isContextEntry(entry)) {
			const tokens = tokenOf(entry);
			// Hard cap: a single entry larger than the budget is not kept.
			if (tokens > tokenBudget) break;
			if (accumulated + tokens > tokenBudget) break;
			accumulated += tokens;
		}
		i -= 1;
	}
	let start = i + 1;
	// A tail cannot start on a tool result. Do not pull in a huge assistant
	// call; drop the orphan result instead.
	while (start < cutIndex && isToolResult(entries[start])) start += 1;
	return Math.max(0, start);
}

// ---------------------------------------------------------------------------
// Audit records and live handoff log
// ---------------------------------------------------------------------------

type HandoffAudit = {
	foldId: string;
	toolCallId: string;
	handoffEntryId: string | null;
	entryIds: string[];
	handoffTokens: number;
	foldedTokens: number;
	startEntryId: string | null;
	endEntryId: string | null;
	tailStartEntryId: string | null;
	cutEntryId: string | null;
	compactionEntryId?: string | null;
	handoffText: string;
	createdAt: string;
};

function findAudits(branch: SessionEntry[], customType: string): Array<{ entry: SessionEntry; data: any }> {
	return branch
		.filter((entry) => entry.type === "custom" && entry.customType === customType)
		.map((entry) => ({ entry, data: (entry as any).data }));
}

function findConsolidatedFoldIds(branch: SessionEntry[]): Set<string> {
	const ids = new Set<string>();
	for (const { data } of findAudits(branch, CONSOLIDATED_TYPE)) {
		for (const id of data?.foldedFoldIds ?? []) ids.add(id);
	}
	return ids;
}

function findRestoredFoldIds(branch: SessionEntry[]): Set<string> {
	const ids = new Set<string>();
	for (const { data } of findAudits(branch, RESTORED_TYPE)) {
		if (typeof data?.foldId === "string") ids.add(data.foldId);
	}
	return ids;
}

function liveHandoffs(ctx: ExtensionContext, branch: SessionEntry[]): {
	handoffs: HandoffAudit[];
	consolidatedIds: string[];
	tokens: number;
} {
	const consolidated = findConsolidatedFoldIds(branch);
	const restored = findRestoredFoldIds(branch);
	const projection = ctx.sessionManager.buildSessionProjection();
	const visible = new Set(
		projection.entries
			.filter((projected) => projected.messages.length > 0)
			.map((projected) => projected.sourceEntry.id),
	);
	const handoffs = findAudits(branch, HANDOFF_TYPE)
		.map(({ data }) => data as HandoffAudit)
		.filter(
			(audit) =>
				audit?.handoffEntryId &&
				visible.has(audit.handoffEntryId) &&
				!consolidated.has(audit.foldId) &&
				!restored.has(audit.foldId),
		);
	const consolidatedIds: string[] = [];
	let tokens = handoffs.reduce((sum, audit) => sum + (audit.handoffTokens ?? 0), 0);
	for (const projected of projection.entries) {
		if (projected.messages.length === 0) continue;
		const entry = projected.sourceEntry;
		if (entry.type === "custom_message" && entry.customType === CONSOLIDATED_HANDOFF_TYPE) {
			consolidatedIds.push(entry.id);
			tokens += entryTokens(entry);
		}
	}
	return { handoffs, consolidatedIds, tokens };
}

function findWorkstreamStart(branch: SessionEntry[]): number {
	// Chunked progress: a successful handoff protects a tail. The next
	// workstream starts at that tail, not after the audit, so the tail becomes
	// foldable at the following transition. No-op handoffs do not advance the
	// start; consolidation/restore boundaries do.
	let start = Number.POSITIVE_INFINITY;
	for (let i = 0; i < branch.length; i++) {
		const entry = branch[i];
		if (entry.type !== "custom") continue;
		if (entry.customType === HANDOFF_TYPE) {
			const data = entry.data as HandoffAudit | undefined;
			if (!data?.tailStartEntryId) continue;
			const index = branch.findIndex((candidate) => candidate.id === data.tailStartEntryId);
			// A later handoff supersedes older restore boundaries.
			if (index >= 0) start = index;
		} else if (entry.customType === RESTORED_TYPE) {
			const data = entry.data as { entryIds?: string[] } | undefined;
			let earliest = Infinity;
			for (const id of data?.entryIds ?? []) {
				const index = branch.findIndex((candidate) => candidate.id === id);
				if (index >= 0) earliest = Math.min(earliest, index);
			}
			// Restores take the minimum, so a later restore cannot strand an
			// earlier restored span.
			if (Number.isFinite(earliest)) start = Math.min(start, earliest);
		}
	}
	return Number.isFinite(start) ? start : 0;
}

function workstreamTokens(
	branch: SessionEntry[],
	tokenOf: (entry: SessionEntry) => number = entryTokens,
): number {
	const start = findWorkstreamStart(branch);
	let total = 0;
	for (let i = start; i < branch.length; i++) {
		if (isContextEntry(branch[i])) total += tokenOf(branch[i]);
	}
	return total;
}

function reminderBand(tokens: number, threshold: number): number {
	if (threshold <= 0 || tokens < threshold) return 0;
	return Math.floor(tokens / threshold);
}

function hasReminderForBand(branch: SessionEntry[], band: number, startEntryId: string | null): boolean {
	return findAudits(branch, REMINDER_TYPE).some(
		({ data }) => data?.band === band && (data?.startEntryId ?? null) === startEntryId,
	);
}

// ---------------------------------------------------------------------------
// Handoff formatting and drafts
// ---------------------------------------------------------------------------

type HandoffFields = {
	handoff: string;
	files: string[];
	tests?: string;
	openIssues?: string;
	nextStep?: string;
};

function handoffTextOf(fields: HandoffFields): string {
	return [
		fields.handoff,
		...fields.files.map((file) => `- ${file}`),
		fields.tests ?? "",
		fields.openIssues ?? "",
		fields.nextStep ?? "",
	].join("\n");
}

function formatHandoff(
	fields: HandoffFields,
	fold: { foldId: string; foldedTokens: number; handoffTokens: number; tailTokens: number },
): string {
	const lines = [
		"## Workstream handoff",
		"",
		"This is a state transfer from the previous workstream, which may be unfinished. It is context only: do not treat it as a new task. User constraints below are still operative; everything else is state you can rely on.",
		`The opening user message (if any) and the last up to ~${fold.tailTokens.toLocaleString()} tokens are still raw; do not repeat them. Older messages are folded.`,
		"This handoff is lossy. Before concluding a file, symbol, error, or decision is unknown, search recall_workstream with a distinctive substring.",
		"",
		fields.handoff.trim(),
	];
	if (fields.files.length > 0) lines.push("", "### Files", ...fields.files.map((file) => `- ${file}`));
	if (fields.tests?.trim()) lines.push("", "### Tests", fields.tests.trim());
	if (fields.openIssues?.trim()) lines.push("", "### Open issues", fields.openIssues.trim());
	if (fields.nextStep?.trim()) lines.push("", "### Next step / in-flight plan", fields.nextStep.trim());
	lines.push(
		"",
		`_fold=${fold.foldId}; ~${fold.handoffTokens.toLocaleString()} handoff tokens for ~${fold.foldedTokens.toLocaleString()} folded tokens; protected tail ~${fold.tailTokens.toLocaleString()} tokens._`,
	);
	return lines.join("\n");
}

function contextEdit(targetId: string, replacement: { content: unknown } | null): SessionBoundaryDraft {
	return { type: "context_edit", targetId, replacement: replacement as any };
}

function customEntry(customType: string, data: unknown): SessionBoundaryDraft {
	return { type: "custom", customType, data };
}

function customMessage(customType: string, content: string, details?: unknown): SessionBoundaryDraft {
	return { type: "custom_message", customType, content, display: true, details };
}

type BuildResult =
	| { drafts: SessionBoundaryDraft[]; audit: HandoffAudit; tailTokens: number }
	| { skip: { tailStartEntryId: string | null; compactionEntryId: string | null; reason: string } }
	| { error: string };

function findCompactionIndex(
	branch: SessionEntry[],
	start: number,
	cutIndex: number,
	ignoredCompactionIds: Set<string> = new Set(),
): number {
	let last = -1;
	for (let i = start; i < cutIndex; i++) {
		const entry = branch[i];
		if (entry.type === "compaction" && !ignoredCompactionIds.has(entry.id)) last = i;
	}
	return last;
}

function buildHandoffDrafts(
	ctx: ExtensionContext,
	branch: SessionEntry[],
	cutIndex: number,
	fields: HandoffFields,
	foldId: string,
	toolCallId: string,
): BuildResult {
	const start = findWorkstreamStart(branch);
	const tailStart = computeTailStart(branch, cutIndex, config.protectedTailTokens);
	const handledCompactions = new Set(
		findAudits(branch, HANDOFF_TYPE)
			.map(({ data }) => (data as HandoffAudit | undefined)?.compactionEntryId)
			.filter((id): id is string => typeof id === "string"),
	);
	const compactionIndex = findCompactionIndex(branch, start, cutIndex, handledCompactions);
	if (compactionIndex >= 0) {
		const compaction = branch[compactionIndex];
		const firstKeptId = compaction.type === "compaction" ? compaction.firstKeptEntryId : null;
		const firstKeptIndex = firstKeptId
			? branch.findIndex((entry) => entry.id === firstKeptId)
			: -1;
		let skipTo = firstKeptIndex >= 0 && firstKeptIndex <= compactionIndex ? firstKeptIndex : compactionIndex;
		skipTo = Math.max(start, skipTo);
		// Do not start on a tool result; its call may be on the compacted side.
		while (skipTo < cutIndex && isToolResult(branch[skipTo])) skipTo += 1;
		if (skipTo >= cutIndex) skipTo = cutIndex;
		return {
			skip: {
				tailStartEntryId: branch[skipTo]?.id ?? branch[cutIndex]?.id ?? null,
				compactionEntryId: compaction.id,
				reason: "pi compacted inside this workstream; boundary advanced to the kept context instead of writing an invisible handoff.",
			},
		};
	}
	const foldEnd = tailStart - 1;
	if (foldEnd < start) return { error: "no completed work before the protected tail." };
	const range = branch.slice(start, foldEnd + 1);
	const projection = ctx.sessionManager.buildSessionProjection();
	const visibleIds = new Set(
		projection.entries
			.filter((projected) => projected.messages.length > 0)
			.map((projected) => projected.sourceEntry.id),
	);
	const visibleContext = range.filter(isContextEntry).filter((entry) => visibleIds.has(entry.id));
	const { foldable } = splitOpeningUser(visibleContext);
	if (foldable.length === 0) return { error: "no visible agent work to fold." };
	const target = foldable.find(isAssistantMessage);
	if (!target) return { error: "no visible assistant work to anchor the handoff after the opening user message." };

	const validation = validateRange(foldable);
	if (validation.error) return { error: validation.error };

	const foldedTokens = foldable.reduce((sum, entry) => sum + entryTokens(entry), 0);
	const rawHandoffTokens = textTokens(handoffTextOf(fields));
	const tailTokens = rangeTailTokens(branch, tailStart, cutIndex, visibleIds);
	let content = formatHandoff(fields, { foldId, foldedTokens, handoffTokens: rawHandoffTokens, tailTokens });
	let handoffTokens = textTokens(content);
	content = formatHandoff(fields, { foldId, foldedTokens, handoffTokens, tailTokens });
	handoffTokens = textTokens(content);
	if (!foldReducesContext(foldedTokens, handoffTokens)) {
		return {
			error: `handoff is ~${handoffTokens.toLocaleString()} tokens for a ~${foldedTokens.toLocaleString()}-token folded span; folding would not reduce context. Leave the workstream raw and fold at a larger boundary.`,
		};
	}
	const maxHandoff = effectiveMaxHandoff(ctx);
	if (handoffTokens > maxHandoff) {
		return {
			error: `handoff is ~${handoffTokens.toLocaleString()} tokens; the working-context budget allows at most ${maxHandoff.toLocaleString()}. Shorten it, use pointers/recall, or consolidate.`,
		};
	}
	const live = liveHandoffs(ctx, branch);
	if (wouldExceedBudget(live.tokens, handoffTokens, handoffBudget(ctx))) {
		return {
			error: `handoff would make the live log ~${(live.tokens + handoffTokens).toLocaleString()} tokens (budget ${handoffBudget(ctx).toLocaleString()}). Call consolidate_handoffs first or shorten the handoff.`,
		};
	}
	const entryIds = foldable.map((entry) => entry.id);
	const drafts: SessionBoundaryDraft[] = [
		contextEdit(target.id, { content }),
		...foldable.filter((entry) => entry.id !== target.id).map((entry) => contextEdit(entry.id, null)),
		customEntry(HANDOFF_TYPE, {
			foldId,
			toolCallId,
			handoffEntryId: target.id,
			entryIds,
			handoffTokens,
			foldedTokens,
			startEntryId: foldable[0]?.id ?? null,
			endEntryId: foldable[foldable.length - 1]?.id ?? null,
			tailStartEntryId: branch[tailStart]?.id ?? branch[cutIndex]?.id ?? null,
			cutEntryId: branch[cutIndex]?.id ?? null,
			handoffText: handoffTextOf(fields),
			createdAt: new Date().toISOString(),
		} satisfies HandoffAudit),
	];
	return {
		drafts,
		audit: {
			foldId,
			toolCallId,
			handoffEntryId: target.id,
			entryIds,
			handoffTokens,
			foldedTokens,
			startEntryId: foldable[0]?.id ?? null,
			endEntryId: foldable[foldable.length - 1]?.id ?? null,
			tailStartEntryId: branch[tailStart]?.id ?? branch[cutIndex]?.id ?? null,
			cutEntryId: branch[cutIndex]?.id ?? null,
			handoffText: handoffTextOf(fields),
			createdAt: new Date().toISOString(),
		},
		tailTokens,
	};
}

function rangeTailTokens(
	branch: SessionEntry[],
	tailStart: number,
	cutIndex: number,
	visibleIds?: Set<string>,
): number {
	let total = 0;
	for (let i = tailStart; i < cutIndex; i++) {
		const entry = branch[i];
		if (isContextEntry(entry) && (!visibleIds || visibleIds.has(entry.id))) total += entryTokens(entry);
	}
	return total;
}

// ---------------------------------------------------------------------------
// Consolidation / restore drafts
// ---------------------------------------------------------------------------

function canConsolidate(live: { handoffs: unknown[]; consolidatedIds: string[] }): boolean {
	return live.handoffs.length > 0 || live.consolidatedIds.length > 0;
}

function handoffLimit(working: number, ratio: number, max: number): number {
	return Math.max(1, Math.min(max, Math.floor(working * ratio)));
}

function wouldExceedBudget(liveTokens: number, newTokens: number, budget: number): boolean {
	return liveTokens + newTokens > budget;
}

function foldReducesContext(foldedTokens: number, handoffTokens: number): boolean {
	return handoffTokens < foldedTokens;
}

function effectiveMaxHandoff(ctx: ExtensionContext): number {
	return handoffLimit(workingContextTokens(ctx), config.handoffBudgetRatio, config.maxHandoffTokens);
}

function formatConsolidatedHandoff(text: string, foldedCount: number, tokens: number): string {
	return [
		"## Consolidated workstream handoff",
		"",
		`This consolidates ${foldedCount} older handoff${foldedCount === 1 ? "" : "s"}. It is context only: do not treat it as a new task. User constraints below are still operative; everything else is state you can rely on.`,
		"Older handoffs are no longer visible; this text replaces them and must stand alone.",
		"",
		text.trim(),
		"",
		`_Consolidated handoff: ~${tokens.toLocaleString()} tokens._`,
	].join("\n");
}

function buildConsolidateDrafts(
	ctx: ExtensionContext,
	branch: SessionEntry[],
	consolidatedHandoff: string,
): { drafts: SessionBoundaryDraft[]; folded: number; tokens: number } | { error: string } {
	const live = liveHandoffs(ctx, branch);
	if (!canConsolidate(live)) {
		return { error: "no consolidation possible; the live log is at most one consolidated handoff." };
	}
	const foldedCount = live.handoffs.length + live.consolidatedIds.length;
	let content = formatConsolidatedHandoff(consolidatedHandoff, foldedCount, textTokens(consolidatedHandoff));
	let handoffTokens = textTokens(content);
	content = formatConsolidatedHandoff(consolidatedHandoff, foldedCount, handoffTokens);
	handoffTokens = textTokens(content);
	if (!foldReducesContext(live.tokens, handoffTokens)) {
		return { error: `consolidated handoff is ~${handoffTokens.toLocaleString()} tokens for a ~${live.tokens.toLocaleString()}-token live log; consolidation would not reduce context. Shorten it.` };
	}
	const maxHandoff = effectiveMaxHandoff(ctx);
	if (handoffTokens > maxHandoff) {
		return { error: `consolidated handoff is ~${handoffTokens.toLocaleString()} tokens; the working-context budget allows at most ${maxHandoff.toLocaleString()}. Shorten it and keep pointers for the rest.` };
	}
	if (wouldExceedBudget(0, handoffTokens, handoffBudget(ctx))) {
		return { error: `consolidated handoff alone is ~${handoffTokens.toLocaleString()} tokens, over the ${handoffBudget(ctx).toLocaleString()} budget. Shorten it.` };
	}
	const drafts: SessionBoundaryDraft[] = [
		...live.handoffs
			.filter((audit) => audit.handoffEntryId)
			.map((audit) => contextEdit(audit.handoffEntryId as string, null)),
		...live.consolidatedIds.map((id) => contextEdit(id, null)),
		customMessage(CONSOLIDATED_HANDOFF_TYPE, content, {
			foldedFoldIds: live.handoffs.map((audit) => audit.foldId),
			foldedConsolidatedIds: live.consolidatedIds,
			handoffTokens,
			createdAt: new Date().toISOString(),
		}),
		customEntry(CONSOLIDATED_TYPE, {
			foldedFoldIds: live.handoffs.map((audit) => audit.foldId),
			foldedConsolidatedIds: live.consolidatedIds,
			handoffTokens,
			createdAt: new Date().toISOString(),
		}),
	];
	return { drafts, folded: live.handoffs.length + live.consolidatedIds.length, tokens: handoffTokens };
}

function buildRestoreDrafts(
	ctx: ExtensionContext,
	branch: SessionEntry[],
	foldId: string,
): { drafts: SessionBoundaryDraft[]; restored: number; tokens: number } | { error: string } {
	if (findConsolidatedFoldIds(branch).has(foldId)) {
		return { error: `fold ${foldId} was consolidated; restore is not available after consolidation. Use recall.` };
	}
	if (findRestoredFoldIds(branch).has(foldId)) {
		return { error: `fold ${foldId} was already restored. If the span was re-folded, restore the newer fold ID.` };
	}
	const audits = findAudits(branch, HANDOFF_TYPE).map(({ data }) => data as HandoffAudit);
	const auditIndex = audits.findIndex((candidate) => candidate?.foldId === foldId);
	const audit = auditIndex >= 0 ? audits[auditIndex] : undefined;
	if (!audit) return { error: `fold ${foldId} not found in this branch.` };
	const later = audits.slice(auditIndex + 1).filter((candidate) => candidate?.foldId !== foldId && candidate?.entryIds?.length);
	const overlap = later.some((candidate) => candidate.entryIds.some((id) => audit.entryIds.includes(id)));
	if (overlap) {
		return { error: `fold ${foldId} was re-folded by a later handoff; restoring it would duplicate context. Restore the newer fold instead.` };
	}
	if (audit.entryIds.length === 0) return { error: `fold ${foldId} has no restorable entries (no-op handoff).` };
	// Compaction-only view: context edits (including this fold's omissions) are
	// intentionally ignored, otherwise every fold would look "outside context".
	const inContext = new Set(ctx.sessionManager.buildContextEntries().map((entry) => entry.id));
	const missing = audit.entryIds.filter((id) => !inContext.has(id));
	if (missing.length > 0) {
		return { error: `fold ${foldId} is outside the current compacted context (${missing.length} entries were dropped by pi compaction); restore cannot re-expand it. Use recall.` };
	}

	const drafts: SessionBoundaryDraft[] = [];
	let restored = 0;
	let tokens = 0;
	for (const id of audit.entryIds) {
		const entry = branch.find((candidate) => candidate.id === id);
		if (!entry) continue;
		if (entry.type === "message" && entry.message.role !== "system") {
			drafts.push(contextEdit(id, { content: (entry.message as any).content }));
			restored += 1;
			tokens += entryTokens(entry);
		} else if (entry.type === "custom_message") {
			drafts.push(contextEdit(id, { content: entry.content }));
			restored += 1;
			tokens += entryTokens(entry);
		}
	}
	drafts.push(
		customEntry(RESTORED_TYPE, {
			foldId,
			entryIds: audit.entryIds,
			restored,
			tokens,
			restoredAt: new Date().toISOString(),
		}),
	);
	return { drafts, restored, tokens };
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

function disabledError() {
	return {
		content: [{ type: "text" as const, text: "tail compaction is disabled by configuration." }],
		details: { error: "disabled" },
		isError: true,
	};
}

function toolError(text: string) {
	return {
		content: [{ type: "text" as const, text: `tail compaction rejected: ${text}` }],
		details: { error: text },
		isError: true,
	};
}

const beginTool = defineTool({
	name: "begin_workstream",
	label: "Begin Workstream",
	description:
		"Fold the previous workstream into a handoff and start the next one. A new goal, feature set, or phase counts as a new workstream even in the same repository and even if you start it on your own; a new user message is not required. Call it alone in its turn, before any tool call for the new work. It does not terminate. A handoff is a state transfer, not a progress report: carry everything the next turn might need, including operative user constraints, resolved back-references, state, decisions, open questions, risks, and pointers.",
	promptSnippet: "Fold the previous workstream into a handoff and start the next one",
	promptGuidelines: [
		"Call begin_workstream only at a transition between workstreams, alone in its turn, before any tool call for the new work. A new goal, feature set, or phase is a new workstream even if it touches the same repository and even without a new user message; you may transition on your own plan. A correction, clarification, or next step of the task you are already doing is not.",
		"Fold after the previous task is finished and before you start tool work on the next. You may use the first assistant turn of the new workstream for this, including planning/thinking in that turn. Do not fold merely because you are done; the user may still steer. But a new goal or phase after done is a transition; do not wait for a user message.",
		"Do not skip the transition to save a turn. A transition turn is cheaper than carrying a mixed workstream; the next turn is the new work. If begin_workstream is rejected for budget, consolidate and retry — a rejection means nothing was folded.",
		"When in doubt, choose the transition if the goal/scope changed, your prioritization was rejected, or you started a new phase. A pure correction, clarification, or next step of the task you are already doing is not a transition.",
		"Write a full handoff: include a fact when in doubt; a few extra tokens cost less than a lost constraint. State the new workstream's goal and first concrete action, not only next steps.",
		"Carry every user instruction that still applies, in order, quoting exact wording for naming, format, scope, and do-not constraints. If a later message overrides an earlier one, carry the later one and say what it supersedes. Resolve back-references such as 'it', 'that test', 'the other one', or 'same pattern' to the concrete file, symbol, or decision.",
		"The opening user message and the recent tail stay verbatim; do not repeat them. Older messages are folded, including their user messages. Do not fold a workstream shorter than a few exchanges.",
		"If the handoff will not fit, cut narration, history, and logs first; use a pointer (path, symbol, fold ID) instead of dropping a constraint or the next action.",
		"If begin_workstream is rejected for budget, call consolidate_handoffs alone with a consolidated handoff that fits, then retry begin_workstream with the same handoff.",
	],
	parameters: Type.Object({
		handoff: Type.String({ description: "State transfer for the next workstream: operative user constraints (quote exact wording), resolved back-references, goal and first action, files/commands/tests, decisions, rejected alternatives, open questions, risks, and pointers. Include a fact when in doubt." }),
		files: Type.Optional(Type.Array(Type.String(), { description: "Files to carry." })),
		tests: Type.Optional(Type.String({ description: "Build/test commands and status." })),
		openIssues: Type.Optional(Type.String({ description: "Open questions, risks, blockers." })),
		nextStep: Type.Optional(Type.String({ description: "Next concrete action." })),
	}),
	async execute(toolCallId, params, _signal, _onUpdate, ctx: ExtensionContext) {
		if (!config.enabled) return disabledError();
		const branch = ctx.sessionManager.getBranch();
		if (!isOnlyToolCallInLastAssistant(branch)) return toolError("begin_workstream must be the only tool call in its turn.");
		if (!params.handoff.trim()) return toolError("handoff is empty.");
		const cutIndex = branch.map((entry) => isAssistantMessage(entry)).lastIndexOf(true);
		if (cutIndex < 0) return toolError("no current assistant turn found.");
		const fields: HandoffFields = {
			handoff: params.handoff,
			files: (params.files ?? []).slice(0, 50),
			tests: params.tests,
			openIssues: params.openIssues,
			nextStep: params.nextStep,
		};
		const foldId = `handoff-${Date.now().toString(36)}-${randomUUID().slice(0, 8)}`;
		const built = buildHandoffDrafts(ctx, branch, cutIndex, fields, foldId, toolCallId);
		if ("error" in built) {
			log(`begin rejected handoff=${foldId}: ${built.error}`);
			return toolError(built.error);
		}
		if ("skip" in built) {
			debug(`begin queued compaction skip handoff=${foldId} tailStart=${built.skip.tailStartEntryId}`);
			return {
				content: [{ type: "text" as const, text: `Recorded (${foldId}). Pi compacted this span; nothing was folded. Continue; fold again at the next transition.` }],
				details: { foldId, toolCallId, skip: true, tailStartEntryId: built.skip.tailStartEntryId },
			};
		}
		const liveAfter = liveHandoffs(ctx, branch).tokens + built.audit.handoffTokens;
		const budget = handoffBudget(ctx);
		debug(`begin validated handoff=${foldId} folded=${built.audit.foldedTokens} handoff=${built.audit.handoffTokens} tail=${built.tailTokens} log=${liveAfter}/${budget}`);
		return {
			content: [{ type: "text" as const, text: `Recorded (${foldId}): ~${built.audit.handoffTokens.toLocaleString()} handoff tokens for ~${built.audit.foldedTokens.toLocaleString()} folded tokens; protected tail ~${built.tailTokens.toLocaleString()}; handoff log ~${liveAfter.toLocaleString()}/${budget.toLocaleString()} tokens. Applied at end of turn. If it is skipped or the turn aborts, nothing was folded.` }],
			details: {
				foldId,
				toolCallId,
				skip: false,
				handoffTokens: built.audit.handoffTokens,
				foldedTokens: built.audit.foldedTokens,
				tailTokens: built.tailTokens,
				liveHandoffTokens: liveAfter,
				handoffBudget: budget,
			},
		};
	},
});

const consolidateTool = defineTool({
	name: "consolidate_handoffs",
	label: "Consolidate Handoffs",
	description:
		"Fold all live workstream handoffs into one consolidated handoff. Call it alone in its turn. Use only when begin_workstream is rejected for budget or another fold would not fit; never preemptively. The older handoffs become invisible; this text replaces them, so restate the session's original goal, every constraint that must never be violated, current state, open issues, and pointers. It is delivered as a user message: write a factual brief, not commands.",
	promptSnippet: "Fold live workstream handoffs into one consolidated handoff",
	promptGuidelines: [
		"Use consolidate_handoffs only when begin_workstream rejects for budget or another fold would not fit; consolidation is lossy.",
		"Restate the session's original goal and every constraint that must never be violated, then state, open issues, and pointers. Do not just summarize activity.",
		"It is delivered as a user message: write a factual brief, not commands; mark superseded items as superseded.",
	],
	parameters: Type.Object({
		handoff: Type.String({ description: "Consolidated handoff: original goal, operative constraints, current state, open issues, pointers. Must stand alone." }),
	}),
	async execute(_toolCallId, params, _signal, _onUpdate, ctx: ExtensionContext) {
		if (!config.enabled) return disabledError();
		if (!isOnlyToolCallInLastAssistant(ctx.sessionManager.getBranch())) return toolError("consolidate_handoffs must be the only tool call in its turn.");
		if (!params.handoff.trim()) return toolError("handoff is empty.");
		const built = buildConsolidateDrafts(ctx, ctx.sessionManager.getBranch(), params.handoff);
		if ("error" in built) {
			log(`consolidate rejected: ${built.error}`);
			return toolError(built.error);
		}
		return {
			content: [{ type: "text" as const, text: `Consolidation recorded: ${built.folded} live handoff(s) will be replaced by one consolidated handoff (~${built.tokens.toLocaleString()} tokens). Applied at end of turn.` }],
			details: { folded: built.folded, handoffTokens: built.tokens },
		};
	},
});

const recallTool = defineTool({
	name: "recall_workstream",
	label: "Recall Workstream",
	description:
		"Search history from before the current workstream when a handoff lacks a detail. It does not search what is still visible in the current workstream. Search by file path, symbol, error, formula, or distinctive phrase. Results include entry IDs and, when known, fold IDs. Put anything you recover into the next handoff.",
	promptSnippet: "Search folded history for an omitted detail",
	promptGuidelines: [
		"Use recall_workstream when a handoff lacks a specific file path, symbol, error, formula, back-reference, or decision detail.",
		"Search with a distinctive keyword, file path, error string, or symbol. Put recovered facts into the next handoff.",
	],
	parameters: Type.Object({
		query: Type.String({ description: "Case-insensitive substring to search for." }),
		limit: Type.Optional(Type.Number({ description: "Maximum matches (default 5, max 20)." })),
	}),
	async execute(_toolCallId, params, _signal, _onUpdate, ctx: ExtensionContext) {
		if (!config.enabled) return disabledError();
		const query = params.query.trim();
		if (query.length < 2) return toolError("query must be at least 2 characters.");
		const limit = Math.max(1, Math.min(20, Math.floor(params.limit ?? 5)));
		const branch = ctx.sessionManager.getBranch();
		const historyEnd = findWorkstreamStart(branch);
		const needle = query.toLowerCase();
		const matches: { entryId: string; role: string; timestamp: string; foldId?: string; snippet: string }[] = [];
		const auditFoldByEntry = new Map<string, string>();
		for (const { data } of findAudits(branch, HANDOFF_TYPE)) {
			for (const id of data?.entryIds ?? []) auditFoldByEntry.set(id, data.foldId);
		}
		for (const entry of branch.slice(0, historyEnd)) {
			if (matches.length >= limit) break;
			if (entry.type === "message" && entry.message.role === "system") continue;
			if (entry.type !== "message" && entry.type !== "custom_message") continue;
			const text = textOfEntry(entry).replace(/\s+/g, " ");
			const at = text.toLowerCase().indexOf(needle);
			if (at < 0) continue;
			const start = Math.max(0, at - 180);
			const end = Math.min(text.length, at + needle.length + 240);
			const snippet = `${start > 0 ? "…" : ""}${text.slice(start, end)}${end < text.length ? "…" : ""}`;
			const role = entry.type === "message" ? (entry.message as any).role : `custom:${entry.customType}`;
			matches.push({ entryId: entry.id, role, timestamp: entry.timestamp, foldId: auditFoldByEntry.get(entry.id), snippet });
			if (matches.length >= limit) break;
		}
		// Handoff text lives in audit data, not in raw entries.
		for (const { data } of findAudits(branch, HANDOFF_TYPE)) {
			if (matches.length >= limit) break;
			const text = String(data?.handoffText ?? "");
			const at = text.toLowerCase().indexOf(needle);
			if (at < 0) continue;
			const start = Math.max(0, at - 180);
			const end = Math.min(text.length, at + needle.length + 240);
			matches.push({
				entryId: data.handoffEntryId ?? data.foldId,
				role: "handoff",
				timestamp: data.createdAt ?? "",
				foldId: data.foldId,
				snippet: `${start > 0 ? "…" : ""}${text.slice(start, end)}${end < text.length ? "…" : ""}`,
			});
			if (matches.length >= limit) break;
		}
		// Consolidated-handoff text is a custom message, not a per-workstream audit.
		for (const entry of branch) {
			if (matches.length >= limit) break;
			if (entry.type !== "custom_message" || entry.customType !== CONSOLIDATED_HANDOFF_TYPE) continue;
			const text = textOfEntry(entry).replace(/\s+/g, " ");
			const at = text.toLowerCase().indexOf(needle);
			if (at < 0) continue;
			const start = Math.max(0, at - 180);
			const end = Math.min(text.length, at + needle.length + 240);
			matches.push({
				entryId: entry.id,
				role: "consolidated-handoff",
				timestamp: entry.timestamp,
				snippet: `${start > 0 ? "…" : ""}${text.slice(start, end)}${end < text.length ? "…" : ""}`,
			});
		}
		if (matches.length === 0) {
			return {
				content: [{ type: "text" as const, text: `No folded/history matches for "${query}". Try a shorter or more distinctive file path, symbol, or error string.` }],
				details: { query, matches: [] },
			};
		}
		const lines = matches.map(
			(match, index) =>
				`${index + 1}. [${match.role}] ${match.entryId} ${match.timestamp}${match.foldId ? ` fold=${match.foldId}` : ""}\n${match.snippet}`,
		);
		return {
			content: [{ type: "text" as const, text: `Matches for "${query}":\n\n${lines.join("\n\n")}` }],
			details: { query, matches },
		};
	},
});

const restoreTool = defineTool({
	name: "restore_workstream",
	label: "Restore Workstream",
	description:
		"Re-expand a folded workstream from raw session history. Call it alone in its turn. It brings back the entire folded span, undoing that fold's saving, and invalidates the handoff prefix. Prefer recall for a single detail. Consolidated folds cannot be restored.",
	promptSnippet: "Re-expand a folded workstream when exact raw context is required",
	promptGuidelines: [
		"Use restore_workstream only when recall_workstream is insufficient and exact raw context is required. Prefer one recall query at a time; recall again rather than restoring.",
		"Restore brings back the entire folded span and undoes that fold's saving.",
	],
	parameters: Type.Object({
		foldId: Type.String({ description: "Fold ID from a handoff footer or a recall match." }),
	}),
	async execute(_toolCallId, params, _signal, _onUpdate, ctx: ExtensionContext) {
		if (!config.enabled) return disabledError();
		if (!isOnlyToolCallInLastAssistant(ctx.sessionManager.getBranch())) return toolError("restore_workstream must be the only tool call in its turn.");
		const branch = ctx.sessionManager.getBranch();
		const built = buildRestoreDrafts(ctx, branch, params.foldId);
		if ("error" in built) return toolError(built.error);
		return {
			content: [{ type: "text" as const, text: `Restore recorded for ${params.foldId}: ${built.restored} raw entries will return at end of turn.` }],
			details: { foldId: params.foldId, entries: built.restored, tokens: built.tokens },
		};
	},
});

// ---------------------------------------------------------------------------
// Extension
// ---------------------------------------------------------------------------

export default function (pi: ExtensionAPI) {
	config = loadGlobalConfig();
	log("tail-compaction loaded");

	pi.on("session_start", (_event, ctx) => {
		const project = ctx.isProjectTrusted()
			? readJson(configPath(join(ctx.cwd, CONFIG_DIR_NAME)))
			: {};
		config = applyEnv(mergeConfig(loadGlobalConfig(), project));
		log(
			`session_start file=${ctx.sessionManager.getSessionFile() ?? ""} enabled=${config.enabled} tail=${config.protectedTailTokens} budget=${handoffBudget(ctx)}`,
		);
	});

	pi.on("turn_end", (event, ctx) => {
		if (!config.enabled) return;
		if (event.outcome !== "completed") {
			const pending = event.toolResults
				.filter((result) => !result.isError)
				.map((result) => result.toolName)
				.filter((name) => name === "begin_workstream" || name === "consolidate_handoffs" || name === "restore_workstream");
			if (pending.length > 0) {
				return {
					entries: [
						...event.entries,
						customMessage(
							"tail-compaction-error",
							`Tail compaction was not applied because the turn ${event.outcome}; nothing was folded. Raw context is intact; retry the transition if needed.`,
							{ outcome: event.outcome, tools: pending },
						),
					],
				};
			}
			debug(`turn_end outcome=${event.outcome}; skip`);
			return;
		}
		const calls = new Map<string, any>();
		const assistant: any = event.message;
		if (assistant?.role === "assistant") {
			for (const block of toolCallBlocks(assistant)) if (typeof block.id === "string") calls.set(block.id, block);
		}
		const drafts: SessionBoundaryDraft[] = [...event.entries];
		let changed = false;

		for (const result of event.toolResults) {
			if (result.isError) continue;
			const call = calls.get(result.toolCallId);
			if (!call) continue;

			if (call.name === "begin_workstream") {
				const branch = ctx.sessionManager.getBranch();
				const cutIndex = branch.findIndex((entry) => entry.id === event.messageEntryId);
				const resultDetails = result.details as any;
				const foldId = typeof resultDetails?.foldId === "string" ? resultDetails.foldId : `handoff-${Date.now().toString(36)}-${randomUUID().slice(0, 8)}`;
				const fields: HandoffFields = {
					handoff: typeof call.arguments?.handoff === "string" ? call.arguments.handoff : "",
					files: Array.isArray(call.arguments?.files) ? call.arguments.files.slice(0, 50) : [],
					tests: typeof call.arguments?.tests === "string" ? call.arguments.tests : undefined,
					openIssues: typeof call.arguments?.openIssues === "string" ? call.arguments.openIssues : undefined,
					nextStep: typeof call.arguments?.nextStep === "string" ? call.arguments.nextStep : undefined,
				};
				if (cutIndex < 0) {
					log(`begin_workstream cut entry not found for ${result.toolCallId}`);
					continue;
				}
				const built = buildHandoffDrafts(ctx, branch, cutIndex, fields, foldId, result.toolCallId);
				if ("skip" in built) {
					drafts.push(
						customEntry(HANDOFF_TYPE, {
							foldId,
							toolCallId: result.toolCallId,
							handoffEntryId: null,
							entryIds: [],
							handoffTokens: 0,
							foldedTokens: 0,
							startEntryId: null,
							endEntryId: null,
							tailStartEntryId: built.skip.tailStartEntryId,
							cutEntryId: event.messageEntryId ?? null,
							compactionEntryId: built.skip.compactionEntryId,
							handoffText: "",
							createdAt: new Date().toISOString(),
						} satisfies HandoffAudit),
					);
					drafts.push(
						customMessage(
							"tail-compaction-notice",
							"Handoff skipped: pi compacted this span, so nothing was folded. Continue; fold again at the next transition.",
							{ skipped: true, foldId, tailStartEntryId: built.skip.tailStartEntryId },
						),
					);
					changed = true;
					log(`handoff skipped-compaction ${foldId} tailStart=${built.skip.tailStartEntryId}`);
					continue;
				}
				if ("error" in built) {
					const pairingError = /tool (?:result|call)/.test(built.error);
					log(`handoff skipped ${foldId}: ${built.error}${pairingError ? " (advancing boundary)" : ""}`);
					// A deterministic tool-pair error must not repeat forever. Advance to
					// the transition turn; the raw span stays in the prefix.
					const advanceTo = pairingError ? (event.messageEntryId ?? null) : null;
					drafts.push(
						customEntry(HANDOFF_TYPE, {
							foldId,
							toolCallId: result.toolCallId,
							handoffEntryId: null,
							entryIds: [],
							handoffTokens: 0,
							foldedTokens: 0,
							startEntryId: null,
							endEntryId: null,
							tailStartEntryId: advanceTo,
							cutEntryId: branch.findIndex((entry) => entry.id === event.messageEntryId) >= 0 ? event.messageEntryId : null,
							handoffText: "",
							createdAt: new Date().toISOString(),
						} satisfies HandoffAudit),
					);
					drafts.push(customMessage("tail-compaction-error", `Handoff skipped: ${built.error}\nThe previous workstream remains raw. If the handoff was too large, shorten it and call begin_workstream again; otherwise fold at a later, larger boundary.`, { error: built.error, foldId }));
					changed = true;
					continue;
				}
				drafts.push(...built.drafts);
				changed = true;
				log(`handoff applied ${foldId} target=${built.audit.handoffEntryId} folded=${built.audit.entryIds.length} tokens=${built.audit.foldedTokens} handoff=${built.audit.handoffTokens} tail=${built.tailTokens}`);
				continue;
			}

			if (call.name === "consolidate_handoffs") {
				const consolidatedHandoff = typeof call.arguments?.handoff === "string" ? call.arguments.handoff : "";
				const built = buildConsolidateDrafts(ctx, ctx.sessionManager.getBranch(), consolidatedHandoff);
				if ("error" in built) {
					drafts.push(customMessage("tail-compaction-error", `Consolidation failed: ${built.error}`, { error: built.error }));
				} else {
					drafts.push(...built.drafts);
					log(`consolidated handoffs=${built.folded} tokens=${built.tokens}`);
				}
				changed = true;
				continue;
			}

			if (call.name === "restore_workstream") {
				const foldId = typeof call.arguments?.foldId === "string" ? call.arguments.foldId : "";
				const built = buildRestoreDrafts(ctx, ctx.sessionManager.getBranch(), foldId);
				if ("error" in built) {
					drafts.push(customMessage("tail-compaction-error", `Restore failed: ${built.error}`, { error: built.error, foldId }));
				} else {
					drafts.push(...built.drafts);
					log(`restored ${foldId} entries=${built.restored} tokens≈${built.tokens}`);
				}
				changed = true;
			}
		}

		if (!changed) {
			const threshold = config.workstreamReminderTokens;
			if (threshold <= 0) return;
			const branch = ctx.sessionManager.getBranch();
			const tokens = workstreamTokens(branch);
			const band = reminderBand(tokens, threshold);
			if (band < 1) return;
			const start = findWorkstreamStart(branch);
			const startEntryId = branch[start]?.id ?? null;
			if (hasReminderForBand(branch, band, startEntryId)) return;
			const text = [
				`Workstream check: the current workstream has grown to ~${tokens.toLocaleString()} tokens since ${startEntryId ? "its start" : "session start"} without a transition.`,
				"If you have moved to a new goal, scope, or phase — whether from a user request or your own plan — call begin_workstream alone with a full handoff before the next tool call.",
				"If it is still the same workstream, continue; do not fold just because of the token count.",
				"This is a reminder, not a new task.",
			].join(" ");
			log(`workstream reminder tokens=${tokens} band=${band} start=${startEntryId ?? "session"}`);
			return {
				entries: [
					...event.entries,
					customEntry(REMINDER_TYPE, { band, tokens, startEntryId, createdAt: new Date().toISOString() }),
					customMessage("tail-compaction-reminder", text, { band, tokens, startEntryId }),
				],
			};
		}
		return { entries: drafts };
	});

	pi.registerCommand("workstream", {
		description: "Ask the agent to start a new workstream with a handoff before continuing",
		handler: async (args, ctx) => {
			const focus = args.trim() ? ` Focus: ${args.trim()}` : "";
			pi.sendUserMessage(
				`Start a new workstream now. Call begin_workstream alone with a full handoff of the completed previous workstream before any tool call, then continue with the current task.${focus}`,
				{ expandPromptTemplates: false },
			);
			ctx.ui.notify("Asked the agent to start a new workstream.", "info");
		},
	});

	pi.registerCommand("tail-status", {
		description: "Show tail-compaction status and handoff log",
		handler: async (_args, ctx) => {
			const branch = ctx.sessionManager.getBranch();
			const live = liveHandoffs(ctx, branch);
			const start = findWorkstreamStart(branch);
			const startEntry = branch[start];
			const audits = findAudits(branch, HANDOFF_TYPE).map(({ data }) => data as HandoffAudit);
			const applied = audits.filter((audit) => audit?.handoffEntryId).length;
			const skipped = audits.filter((audit) => !audit?.handoffEntryId && audit?.compactionEntryId).length;
			const consolidated = findAudits(branch, CONSOLIDATED_TYPE).length;
			const restored = findAudits(branch, RESTORED_TYPE).length;
			const budget = handoffBudget(ctx);
			const working = workingContextTokens(ctx);
			const lines = [
				"tail compaction",
				`enabled: ${config.enabled}`,
				`protected tail: ${config.protectedTailTokens.toLocaleString()} tokens`,
				`working context: ${working.toLocaleString()} tokens`,
				`handoff budget: ${budget.toLocaleString()} tokens (${Math.round(config.handoffBudgetRatio * 100)}%)`,
				`live handoffs: ${live.handoffs.length}, consolidated: ${live.consolidatedIds.length} (~${live.tokens.toLocaleString()} tokens total)`,
				`folds: ${applied} applied, ${skipped} compaction-skipped, ${consolidated} consolidations, ${restored} restores`,
				`current workstream starts at: ${startEntry?.id ?? "session start"} (${startEntry?.type ?? "none"})`,
				`current workstream: ~${workstreamTokens(branch).toLocaleString()} tokens; reminder every ${config.workstreamReminderTokens > 0 ? config.workstreamReminderTokens.toLocaleString() : "off"} tokens`,
			];
			ctx.ui.notify(lines.join("\n"), "info");
		},
	});

	pi.registerTool(beginTool);
	pi.registerTool(consolidateTool);
	pi.registerTool(recallTool);
	pi.registerTool(restoreTool);
}

// Pure helpers exported for tests.
export const __tailCompactionTest = {
	computeTailStart,
	validateRange,
	hasCompaction,
	splitOpeningUser,
	findCompactionIndex,
	handoffTextOf,
	findWorkstreamStart,
	workstreamTokens,
	reminderBand,
	hasReminderForBand,
	workingContextTokens,
	handoffBudget,
	handoffLimit,
	wouldExceedBudget,
	foldReducesContext,
	canConsolidate,
	buildHandoffDrafts,
	buildRestoreDrafts,
};
