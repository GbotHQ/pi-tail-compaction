import { describe, expect, test } from "bun:test";
import { __tailCompactionTest as T } from "./tail-compaction.ts";

const ts = "2026-01-01T00:00:00.000Z";
const base = (id: string) => ({ id, parentId: null, timestamp: ts });
const user = (id: string, text = id) => ({ ...base(id), type: "message", message: { role: "user", content: [{ type: "text", text }], timestamp: 0 } }) as any;
const assistant = (id: string, text = id) => ({ ...base(id), type: "message", message: { role: "assistant", content: [{ type: "text", text }], timestamp: 0 } }) as any;
const compaction = (id: string, firstKeptEntryId: string) => ({ ...base(id), type: "compaction", summary: "", firstKeptEntryId, tokensBefore: 0 }) as any;

function fakeCtx(branch: any[], hiddenIds: Set<string> = new Set()) {
	const projectionEntries = branch
		.filter((entry) => entry.type === "message" && entry.message.role !== "system")
		.filter((entry) => !hiddenIds.has(entry.id))
		.map((entry) => ({ sourceEntry: entry, messages: [entry.message] }));
	return {
		cwd: "/tmp",
		isProjectTrusted: () => false,
		model: { contextWindow: 1_000_000 },
		getContextUsage: () => ({ contextWindow: 1_000_000, tokens: 0, percent: 0 }),
		sessionManager: {
			buildSessionProjection: () => ({ entries: projectionEntries, messages: [], thinkingLevel: "off", model: null }),
			buildContextEntries: () => branch,
		},
	} as any;
}

describe("buildHandoffDrafts", () => {
	test("keeps the opening user message and replaces the first assistant", () => {
		const branch = [
			user("u1", "TASK: " + "u".repeat(1000)),
			assistant("a1", "work " + "x".repeat(20000)),
			assistant("cut", "begin"),
		];
		const built = T.buildHandoffDrafts(
			fakeCtx(branch),
			branch,
			2,
			{ handoff: "state transfer", files: [] },
			"fold-test",
			"call-cut",
		);
		expect("error" in built).toBe(false);
		if ("error" in built || "skip" in built) throw new Error("expected a fold");
		expect(built.audit.handoffEntryId).toBe("a1");
		expect(built.audit.entryIds).toEqual(["a1"]);
		expect(built.audit.entryIds).not.toContain("u1");
		expect(built.audit.tailStartEntryId).toBe("cut");
	});

	test("skips and advances past a pi compaction in the range", () => {
		const branch = [
			user("u1"),
			assistant("a1"),
			compaction("c1", "u1"),
			assistant("cut", "begin"),
		];
		const built = T.buildHandoffDrafts(
			fakeCtx(branch),
			branch,
			3,
			{ handoff: "state transfer", files: [] },
			"fold-skip",
			"call-cut",
		);
		expect("skip" in built).toBe(true);
		if (!("skip" in built)) throw new Error("expected skip");
		expect(built.skip.tailStartEntryId).toBe("u1");
		expect(built.skip.compactionEntryId).toBe("c1");
	});

	test("does not skip the same compaction twice after a skip audit", () => {
		const skipAudit = {
			...base("skip"),
			type: "custom",
			customType: "tail-compaction-handoff",
			data: {
				foldId: "skip",
				handoffEntryId: null,
				entryIds: [],
				tailStartEntryId: "u1",
				compactionEntryId: "c1",
				handoffTokens: 0,
				foldedTokens: 0,
			},
		} as any;
		const branch = [
			user("u1"),
			assistant("a1", "work " + "x".repeat(20000)),
			compaction("c1", "u1"),
			skipAudit,
			assistant("cut", "begin"),
		];
		const built = T.buildHandoffDrafts(
			fakeCtx(branch),
			branch,
			4,
			{ handoff: "state transfer", files: [] },
			"fold-after-skip",
			"call-cut",
		);
		expect("skip" in built).toBe(false);
		expect("error" in built).toBe(false);
		if ("error" in built || "skip" in built) throw new Error("expected a fold after skip");
		expect(built.audit.handoffEntryId).toBe("a1");
	});

	test("invisible entries do not count toward the fold or become the target", () => {
		const branch = [
			user("u1"),
			assistant("a1", "work " + "x".repeat(20000)),
			assistant("a2", "hidden " + "y".repeat(20000)),
			assistant("cut", "begin"),
		];
		const built = T.buildHandoffDrafts(
			fakeCtx(branch, new Set(["a2"])),
			branch,
			3,
			{ handoff: "state transfer", files: [] },
			"fold-visible",
			"call-cut",
		);
		if ("error" in built || "skip" in built) throw new Error("expected a fold");
		expect(built.audit.handoffEntryId).toBe("a1");
		expect(built.audit.entryIds).toEqual(["a1"]);
		expect(built.audit.foldedTokens).toBeLessThan(8000);
	});

	test("no visible assistant means no fold", () => {
		const branch = [
			user("u1"),
			assistant("a1", "hidden " + "y".repeat(20000)),
			assistant("cut", "begin"),
		];
		const built = T.buildHandoffDrafts(
			fakeCtx(branch, new Set(["a1"])),
			branch,
			2,
			{ handoff: "state transfer", files: [] },
			"fold-hidden",
			"call-cut",
		);
		expect("error" in built).toBe(true);
	});

	test("rejects when the handoff is not smaller than the folded span", () => {
		const branch = [
			user("u1"),
			assistant("a1", "work " + "x".repeat(20000)),
			assistant("cut", "begin"),
		];
		const built = T.buildHandoffDrafts(
			fakeCtx(branch),
			branch,
			2,
			{ handoff: "a much larger handoff " + "y".repeat(40000), files: [] },
			"fold-large",
			"call-cut",
		);
		expect("error" in built).toBe(true);
		if (!("error" in built)) throw new Error("expected reduction rejection");
		expect(built.error).toContain("would not reduce context");
	});
});

test("restore rejects a fold that a later handoff re-folded", () => {
	const h1 = {
		...base("h1"),
		type: "custom",
		customType: "tail-compaction-handoff",
		data: { foldId: "h1", handoffEntryId: "a1", entryIds: ["a1"], handoffTokens: 10, foldedTokens: 100 },
	} as any;
	const h2 = {
		...base("h2"),
		type: "custom",
		customType: "tail-compaction-handoff",
		data: { foldId: "h2", handoffEntryId: "a1", entryIds: ["a1"], handoffTokens: 10, foldedTokens: 100 },
	} as any;
	const branch = [user("u1"), assistant("a1", "work"), h1, user("u2"), assistant("a2", "work2"), h2];
	const built = T.buildRestoreDrafts(fakeCtx(branch), branch, "h1");
	expect("error" in built).toBe(true);
	if (!("error" in built)) throw new Error("expected overlap error");
	expect(built.error).toContain("re-folded");
});
