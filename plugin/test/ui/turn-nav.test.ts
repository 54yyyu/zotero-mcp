import assert from "node:assert/strict";
import { test } from "node:test";
import { turnAt, turnExcerpt } from "../../src/ui/turn-nav.ts";
import type { Message } from "../../src/ui/transcript.ts";

test("the current turn changes only when the next question crosses the reading line", () => {
  const tops = [14, 125, 3400, 3750];
  const at = (line: number) => turnAt(tops.length, i => tops[i]!, line);
  assert.equal(turnAt(0, () => { throw new Error("empty rail"); }, 0), -1);
  assert.deepEqual([0, 14, 124, 125, 3399, 3400, 4000].map(at), [0, 0, 0, 1, 1, 2, 3]);
});

test("large conversations take logarithmic measurements on scroll", () => {
  let measured = 0;
  const active = turnAt(100_000, i => { measured++; return i * 36; }, 80_123 * 36 + 13);
  assert.equal(active, 80_123);
  assert.ok(measured <= 17);
});

test("preview follows its own reply without exposing thoughts, tools, permissions or the next turn", () => {
  const messages: Message[] = [
    { role: "user", id: "u1", text: "Why?", chips: [] },
    { role: "notice", id: "n", level: "warn", message: "notice" },
    { role: "assistant", id: "a1", done: false, blocks: [
      { type: "thought", text: "private" },
      { type: "tool", id: "t", title: "work", status: "done", kind: "read", output: "hidden" },
      { type: "permission", id: "p", title: "secret", kind: "edit", options: [] },
      { type: "text", text: "## First\n**result**" },
      { type: "text", text: "[ref](zotero://select/library/items/ABC)" },
    ] },
    { role: "user", id: "u2", text: "Again?", chips: [] },
    { role: "notice", id: "n2", level: "error", message: "connection failed" },
    { role: "user", id: "u3", text: "Now?", chips: [] },
    { role: "assistant", id: "a3", done: true, blocks: [{ type: "text", text: "长文本".repeat(5_000) }] },
  ];
  assert.equal(turnExcerpt(messages, 0), "First result ref");
  assert.equal(turnExcerpt(messages, 3), "");
  const long = turnExcerpt(messages, 5);
  assert.equal(long.length, 160);
  assert.ok(long.endsWith("…"));
});
