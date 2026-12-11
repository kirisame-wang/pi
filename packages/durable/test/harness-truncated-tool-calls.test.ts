// Tool calls of an answer cut off at its output limit (`length`): never run, answered with errors, asked again (#12414).

import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
	type AssistantMessage,
	fauxAssistantMessage,
	fauxText,
	fauxToolCall,
	type Message,
} from "@earendil-works/pi-ai";
import {
	defineTool,
	GenerationTask,
	LiveDoc,
	MemoryStorage,
	type Storage,
	ToolResultEntry,
	ToolTask,
} from "@earendil-works/pi-durable";
import { obj } from "@earendil-works/pi-schema";
import { afterEach, describe, expect, it } from "vitest";
import { openNodeSqliteStorage } from "../src/storage/sqlite/node.ts";
import { allEntries, type ChatSetup, chatSetup, openChat } from "./chat-support.ts";
import { addHooks, addTool } from "./harness-support.ts";
import { context } from "./session-support.ts";
import { aborted, deferred } from "./task-support.ts";

const directories = new Set<string>();
const killed = new Set<Storage>();

afterEach(async () => {
	for (const storage of killed) await storage.close(context).catch(() => {});
	killed.clear();
	for (const directory of directories) await rm(directory, { recursive: true, force: true });
	directories.clear();
});

function answer(stopReason: "length" | "toolUse", ...ids: string[]): AssistantMessage {
	return fauxAssistantMessage(
		ids.map((id) => fauxToolCall("noop", {}, { id })),
		{ stopReason },
	);
}

/** A tool-calling answer cut off at its output limit. */
const cutOff = (...ids: string[]): AssistantMessage => answer("length", ...ids);
/** A complete tool-calling answer. */
const round = (...ids: string[]): AssistantMessage => answer("toolUse", ...ids);
const DONE = fauxAssistantMessage([fauxText("done")]);

/** A setup whose `noop` tool records the calls it ran. */
function recording(): { setup: ChatSetup; ran: string[] } {
	const setup = chatSetup();
	const ran: string[] = [];
	addTool(
		setup.registry,
		defineTool({
			name: "noop",
			description: "noop",
			parameters: obj({}),
			execute: async (_args, api) => {
				ran.push(api.callId);
				return { output: [] };
			},
		}),
	);
	return { setup, ran };
}

async function chat(configure?: (setup: ChatSetup) => void) {
	const { setup, ran } = recording();
	configure?.(setup);
	const opened = await openChat(new MemoryStorage(), setup);
	const ask = async (type: "input" | "continue" = "input") => {
		const submission = await opened.root.submit(type === "input" ? { type, content: "go" } : { type }, context);
		return submission.wait(context);
	};
	return { setup, ran, ask, ...opened };
}

describe("truncated tool calls", () => {
	// #12414
	it.each(["parallel", "sequential"] as const)(
		"are answered with one error each instead of running, and the model is asked again (%s)",
		async (toolExecution) => {
			const { setup, ran, ask, harness } = await chat((chat) => {
				chat.settings.toolExecution = toolExecution;
			});
			let seen: readonly Message[] = [];
			setup.faux.setResponses([
				cutOff("c1", "c2"),
				(request) => {
					seen = request.messages;
					return round("c3");
				},
				DONE,
			]);
			expect((await ask()).status).toBe("done");
			expect(ran).toEqual(["c3"]);
			const results = seen.filter((message) => message.role === "toolResult");
			expect(results.map((result) => [result.toolCallId, result.isError])).toEqual([
				["c1", true],
				["c2", true],
			]);
			await harness.close(context);
		},
	);

	// #12414
	it("end the run without an answer when the model's next answer is cut off too", async () => {
		const { setup, ran, ask, harness, root } = await chat();
		setup.faux.setResponses([cutOff("c1"), cutOff("c2"), DONE]);
		expect(await ask()).toMatchObject({ status: "unanswered", reason: "output_limit" });
		expect(setup.faux.state.callCount).toBe(2);
		expect(ran).toEqual([]);
		expect((await harness.snapshot(LiveDoc, root.id, context))?.runFailure?.reason).toBe("output_limit");
		// The last round's results are written too, so the context has no call without one.
		expect((await allEntries(root)).at(-1)?.kind).toBe(ToolResultEntry.kind);
		expect(setup.reports).toEqual([]);
		await harness.close(context);
	});

	// #12414
	it("can be continued after they ended a run, with both attempts again", async () => {
		const { setup, ask, harness } = await chat();
		setup.faux.setResponses([cutOff("c1"), cutOff("c2"), cutOff("c3"), DONE]);
		expect((await ask()).status).toBe("unanswered");
		expect((await ask("continue")).status).toBe("done");
		await harness.close(context);
	});

	// #12414
	it("end a run only when they follow each other: a complete round between them starts over", async () => {
		const { setup, ask, harness } = await chat();
		setup.faux.setResponses([cutOff("c1"), round("c2"), cutOff("c3"), DONE]);
		expect((await ask()).status).toBe("done");
		await harness.close(context);
	});

	// #12414
	it("start over after an answer that onYield continues", async () => {
		let yields = 0;
		const { setup, ask, harness } = await chat((chat) =>
			addHooks(chat.registry, GenerationTask, {
				onYield: () => (yields++ === 0 ? { kind: "continue", continue: "keep going" } : undefined),
			}),
		);
		setup.faux.setResponses([cutOff("c1"), DONE, cutOff("c2"), DONE]);
		expect((await ask()).status).toBe("done");
		expect(yields).toBe(2);
		await harness.close(context);
	});

	// #12414
	it("count as turns of the run, whose limit is the reason when both limits are reached", async () => {
		const { setup, ask, harness, root } = await chat();
		await root.configure({ maxTurns: 2 }, context);
		setup.faux.setResponses([cutOff("c1"), cutOff("c2"), DONE]);
		expect(await ask()).toMatchObject({ status: "unanswered", reason: "turn_limit", detail: "2 turns" });
		await harness.close(context);
	});

	// #12414
	it("pass afterTool, which can tell them apart, but not beforeTool", async () => {
		const before: string[] = [];
		const codes: (string | undefined)[] = [];
		const { setup, ask, harness } = await chat((chat) =>
			addHooks(chat.registry, ToolTask, {
				beforeTool: (call) => {
					before.push(call.id);
					return undefined;
				},
				afterTool: (_call, result) => {
					codes.push(result.diagnostics?.[0]?.code);
					return result;
				},
			}),
		);
		setup.faux.setResponses([cutOff("c1"), DONE]);
		await ask();
		expect(before).toEqual([]);
		expect(codes).toEqual(["truncated_call"]);
		await harness.close(context);
	});

	// #12414
	it("report a tool the request did not offer as unavailable, so the model does not ask for it again", async () => {
		const codes: (string | undefined)[] = [];
		const { setup, ask, harness } = await chat((chat) =>
			addHooks(chat.registry, ToolTask, {
				afterTool: (_call, result) => {
					codes.push(result.diagnostics?.[0]?.code);
					return result;
				},
			}),
		);
		setup.faux.setResponses([
			fauxAssistantMessage([fauxToolCall("ghost", {}, { id: "g" })], { stopReason: "length" }),
			DONE,
		]);
		expect((await ask()).status).toBe("done");
		expect(codes).toEqual(["tool_unavailable"]);
		await harness.close(context);
	});

	// #12414
	it("still end the run when the host restarts between the two answers", async () => {
		const directory = await mkdtemp(join(tmpdir(), "pi-durable-truncated-"));
		directories.add(directory);
		const path = join(directory, "session.sqlite");
		const { setup } = recording();
		const asked = deferred();
		setup.faux.setResponses([
			cutOff("c1"),
			(_request, options) => {
				asked.resolve();
				return aborted(options!.signal!);
			},
			cutOff("c2"),
			DONE,
		]);
		const inner = await openNodeSqliteStorage(path);
		let dead = false;
		const storage = new Proxy(inner, {
			get(target, property) {
				const value = Reflect.get(target, property, target);
				if (typeof value !== "function") return value;
				return (...args: unknown[]) => (dead ? new Promise(() => {}) : value.apply(target, args));
			},
		});
		const first = await openChat(storage, setup);
		const { id } = await first.root.submit({ type: "input", content: "go" }, context);
		await asked.promise;
		dead = true;
		killed.add(inner);

		const second = await openChat(await openNodeSqliteStorage(path), setup);
		second.harness.resume();
		const settled = await (await second.harness.submission(id, context))!.wait(context);
		expect(settled).toMatchObject({ status: "unanswered", reason: "output_limit" });
		await second.harness.close(context);
	});
});
