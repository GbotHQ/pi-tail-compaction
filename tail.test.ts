import { describe, expect, test } from "bun:test";
import { __tailCompactionTest as T } from "./tail-compaction.ts";

const ts = "2026-01-01T00:00:00.000Z";
const base = (id: string) => ({ id, parentId: null, timestamp: ts });
const user = (id: string) => ({ ...base(id), type: "message", message: { role: "user", content: [{ type: "text", text: id }], timestamp: 0 } }) as any;
const assistant = (id: string) => ({ ...base(id), type: "message", message: { role: "assistant", content: [{ type: "text", text: id }], timestamp: 0 } }) as any;
const tool = (id: string, callId: string) => ({ ...base(id), type: "message", message: { role: "toolResult", toolCallId: callId, toolName: "read", content: [{ type: "text", text: id }], isError: false, timestamp: 0 } }) as any;
const handoff = (id: string, tailStartEntryId: string | null, handoffEntryId: string | null = "assistant") =>
	({ ...base(id), type: "custom", customType: "tail-compaction-handoff", data: { foldId: id, handoffEntryId, tailStartEntryId, entryIds: [] } }) as any;
const consolidated = (id: string) => ({ ...base(id), type: "custom", customType: "tail-compaction-consolidated", data: { foldedFoldIds: [] } }) as any;
const reminder = (id: string, band: number, startEntryId: string | null) =>
	({ ...base(id), type: "custom", customType: "tail-compaction-reminder", data: { band, startEntryId } }) as any;

describe("protected tail", () => {
	const entries = [
		user("u1"),
		assistant("a1"),
		tool("r1", "c1"),
		assistant("a2"),
		tool("r2", "c2"),
		assistant("cut"),
	];

	test("uses a token budget, not a turn count", () => {
		// 100 tokens per context entry; 250 budget goes back three entries but
		// the boundary lands on a tool result and moves back to its call.
		const start = T.computeTailStart(entries, 5, 250, () => 100);
		expect(start).toBe(3);
	});

	test("a larger budget keeps more entries", () => {
		expect(T.computeTailStart(entries, 5, 450, () => 100)).toBe(1);
	});

	test("a tail never starts on a tool result", () => {
		for (const budget of [50, 100, 150, 200, 250, 300]) {
			const start = T.computeTailStart(entries, 5, budget, () => 100);
			expect(entries[start]?.message?.role).not.toBe("toolResult");
		}
	});

	test("a single huge recent entry is excluded rather than blowing the cap", () => {
		const start = T.computeTailStart(entries, 5, 10, (entry) => (entry.id === "r2" ? 5000 : 100));
		expect(start).toBe(5);
	});

	test("a zero budget disables the protected tail", () => {
		expect(T.computeTailStart(entries, 5, 0, () => 100)).toBe(5);
	});
});

describe("workstream start", () => {
	test("starts at the previous protected tail, not after the audit", () => {
		const branch = [user("u1"), assistant("a1"), tool("r1", "c1"), assistant("cut1"), handoff("h1", "a1"), user("u2"), assistant("a2")];
		expect(T.findWorkstreamStart(branch)).toBe(1);
	});

	test("a no-op handoff does not advance the start", () => {
		const branch = [user("u1"), assistant("a1"), handoff("h1", null, null), user("u2")];
		expect(T.findWorkstreamStart(branch)).toBe(0);
	});

	test("consolidation does not move the workstream start", () => {
		const branch = [user("u1"), assistant("a1"), handoff("h1", "a1"), consolidated("c1"), user("u2")];
		expect(T.findWorkstreamStart(branch)).toBe(1);
	});
});

describe("workstream reminder", () => {
	test("counts only the current workstream, after the previous protected tail", () => {
		const branch = [user("u1"), assistant("a1"), tool("r1", "c1"), assistant("cut1"), handoff("h1", "a1"), user("u2"), assistant("a2")];
		expect(T.workstreamTokens(branch, () => 100)).toBe(500);
	});

	test("bands advance every threshold and do not fire below it", () => {
		expect(T.reminderBand(199_999, 200_000)).toBe(0);
		expect(T.reminderBand(200_000, 200_000)).toBe(1);
		expect(T.reminderBand(399_999, 200_000)).toBe(1);
		expect(T.reminderBand(400_000, 200_000)).toBe(2);
		expect(T.reminderBand(500_000, 0)).toBe(0);
	});

	test("dedupes a band for the same workstream start", () => {
		const branch = [user("u1"), assistant("a1"), reminder("r1", 1, "a1")];
		expect(T.hasReminderForBand(branch, 1, "a1")).toBe(true);
		expect(T.hasReminderForBand(branch, 1, "u1")).toBe(false);
		expect(T.hasReminderForBand(branch, 2, "a1")).toBe(false);
	});
});

describe("pairing", () => {
	test("accepts a complete pair", () => {
		const call = { ...assistant("call"), message: { role: "assistant", content: [{ type: "toolCall", id: "x", name: "read", arguments: {} }], timestamp: 0 } } as any;
		expect(T.validateRange([call, tool("result", "x")]).error).toBeUndefined();
	});

	test("rejects an orphan result", () => {
		expect(T.validateRange([tool("result", "missing")]).error).toBeTruthy();
	});
});

test("handoff limit is the smaller of the 50% budget and the safety max", () => {
	expect(T.handoffLimit(1000, 0.5, 32000)).toBe(500);
	expect(T.handoffLimit(1_000_000, 0.5, 32000)).toBe(32000);
});

test("a single consolidated handoff can be rewritten; an empty log cannot be consolidated", () => {
	expect(T.canConsolidate({ handoffs: [], consolidatedIds: [] })).toBe(false);
	expect(T.canConsolidate({ handoffs: [{}], consolidatedIds: [] })).toBe(true);
	expect(T.canConsolidate({ handoffs: [], consolidatedIds: ["p"] })).toBe(true);
});

test("the new handoff must fit the remaining budget", () => {
	expect(T.wouldExceedBudget(0, 50, 100)).toBe(false);
	expect(T.wouldExceedBudget(0, 100, 100)).toBe(false);
	expect(T.wouldExceedBudget(60, 50, 100)).toBe(true);
	expect(T.wouldExceedBudget(1, 100, 100)).toBe(true);
});

test("detects a pi compaction inside a range", () => {
	expect(T.hasCompaction([user("u1"), assistant("a1")])).toBe(false);
	expect(T.hasCompaction([user("u1"), { type: "compaction", id: "c", parentId: null, timestamp: "x", summary: "", firstKeptEntryId: "u1", tokensBefore: 0 } as any])).toBe(true);
});

test("the latest successful handoff starts the next chunk at its tail", () => {
	const branch = [
		user("u1"),
		assistant("a1"),
		handoff("h1", "a1"),
		user("u2"),
		assistant("a2"),
		handoff("h2", "a2"),
		user("u3"),
	];
	expect(T.findWorkstreamStart(branch)).toBe(4);
});

test("a compaction skip can advance the boundary without a handoff entry", () => {
	const branch = [user("u1"), assistant("a1"), handoff("skip", "a1", null), user("u2")];
	expect(T.findWorkstreamStart(branch)).toBe(1);
});

test("a restore moves the start back to the earliest restored entry", () => {
	const restore = {
		...base("restore"),
		type: "custom",
		customType: "tail-compaction-restored",
		data: { foldId: "h1", entryIds: ["a1", "r1"], restored: 2, tokens: 10 },
	} as any;
	const branch = [user("u1"), assistant("a1"), tool("r1", "c1"), handoff("h1", "a1"), restore, user("u2")];
	expect(T.findWorkstreamStart(branch)).toBe(1);
});

test("finds the latest compaction before the cut", () => {
	const compaction = { ...base("c1"), type: "compaction", summary: "", firstKeptEntryId: "u1", tokensBefore: 0 } as any;
	const entries = [user("u1"), compaction, assistant("a1"), assistant("a2")];
	expect(T.findCompactionIndex(entries, 0, 3)).toBe(1);
	expect(T.findCompactionIndex(entries, 2, 3)).toBe(-1);
});

test("a handoff must be smaller than the span it replaces", () => {
	expect(T.foldReducesContext(100, 50)).toBe(true);
	expect(T.foldReducesContext(100, 100)).toBe(false);
	expect(T.foldReducesContext(100, 150)).toBe(false);
});

test("the opening user message is kept as a root anchor", () => {
	const range = [user("u1"), assistant("a1"), tool("r1", "c1")];
	const split = T.splitOpeningUser(range);
	expect(split.anchor?.id).toBe("u1");
	expect(split.foldable.map((e: any) => e.id)).toEqual(["a1", "r1"]);
});

test("no opening user anchor when the workstream starts with agent work", () => {
	const range = [assistant("a1"), user("u1"), assistant("a2")];
	const split = T.splitOpeningUser(range);
	expect(split.anchor).toBeNull();
	expect(split.foldable.length).toBe(3);
});

test("multiple restores take the earliest boundary, not the last", () => {
	const restoreA = {
		...base("rA"),
		type: "custom",
		customType: "tail-compaction-restored",
		data: { foldId: "h1", entryIds: ["a1"], restored: 1, tokens: 10 },
	} as any;
	const restoreB = {
		...base("rB"),
		type: "custom",
		customType: "tail-compaction-restored",
		data: { foldId: "h2", entryIds: ["a2"], restored: 1, tokens: 10 },
	} as any;
	const branch = [user("u1"), assistant("a1"), handoff("h1", "a1"), restoreA, user("u2"), assistant("a2"), restoreB];
	expect(T.findWorkstreamStart(branch)).toBe(1);
});
