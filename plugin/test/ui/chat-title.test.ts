import assert from "node:assert/strict";
import { test } from "node:test";
import { t } from "../../src/i18n.ts";
import type { ChatEvent, ContextChip, SavedSession } from "../../src/types.ts";
import { Chat } from "../../src/ui/chat.ts";
import { deriveDisplayTitle, localTitle, needsTitlePreview } from "../../src/ui/chat-title.ts";
import { env } from "../../src/ui/dom.ts";
import { FakeHost } from "../../src/ui/fake-host.ts";

env.win = globalThis as typeof env.win;
const generic = [
  "Zotero library paper assistant", "Zotero library side-panel assistant", "Zotero 文献阅读助手配置",
  "Zotero Library & Paper Reading Assistant", "Zotero 文獻閱讀助手設定", "Zotero side panel assistant setup",
  "You run in a Zotero side panel, helping with the user's library", "<zotero-panel-brief>\nhidden",
];
const saved: SavedSession = { id: "old", backend: "codex", cwd: "/mock", agentSessionId: "agent", title: generic[0]!, updatedAt: 1 };
const paper: ContextChip = { kind: "reader", id: "reader:1", auto: true, pinned: false, label: "Chen 等 2020", ref: { libraryID: 1, itemKey: "BM2004AB" } };
const ask = (text: string, chips: ContextChip[] = []): ChatEvent => ({ t: "user", id: "u", text, chips });
const named = (title: string): ChatEvent => ({ t: "session_title", title });
const makeChat = (host: FakeHost) => new Chat({
  host, onChange() {}, blockReason: () => null, turnEnded() {}, setupFailed() {}, sessionChanged() {}, shownChanged() {}, expand: async text => text,
});

test("the history label prefers the latest specific agent title to any later description of its role", () => {
  for (const title of generic) {
    const row = { ...saved, title };
    assert.ok(needsTitlePreview(row), title);
    const actual = "修复 Zotero 文献阅读助手配置中的代理错误";
    assert.equal(deriveDisplayTitle(row, [ask("如何配置代理？"), named("原始主题"), named(actual), named(title)]), actual);
    assert.equal(deriveDisplayTitle(row, [ask("请帮我比较两组实验结果"), named(title)]), "比较两组实验结果");
  }
  assert.equal(needsTitlePreview({ ...saved, title: "Fix Zotero library assistant permissions on Windows" }), false);
});

test("local titles use the real task and paper label without reading selection text, tools or replies", () => {
  const events: ChatEvent[] = [
    ask("你好"), { t: "thought", turn: "t", delta: "private" },
    { t: "tool", turn: "t", id: "x", title: "command", kind: "read", status: "done" },
    { t: "text", turn: "t", delta: "unrelated answer" },
    ask("请总结这篇论文", [{ ...paper, kind: "selection", label: "selection", text: "sensitive" }, paper]),
  ];
  const snapshot = structuredClone(events);
  assert.equal(deriveDisplayTitle(saved, events), "总结这篇论文 · Chen 等 2020");
  assert.deepEqual(events, snapshot);
  assert.equal(deriveDisplayTitle(saved, [ask(t("prompt.short.text"), [paper])]), t("prompt.short.title") + " · Chen 等 2020");
  assert.equal(deriveDisplayTitle(saved, [ask("x".repeat(58) + "🦊fox")]), "x".repeat(58) + "…");
});

test("locked, explicitly sourced and already specific titles need no lookup and never change", () => {
  for (const row of [
    { ...saved, titleLocked: true }, { ...saved, titleSource: "paper" as const },
    { ...saved, titleSource: "question" as const }, { ...saved, title: "Risk scores in the validation cohort" },
  ]) {
    assert.equal(needsTitlePreview(row), false);
    assert.equal(deriveDisplayTitle(row, [ask("replace me"), named("new topic")]), row.title);
  }
});

test("figure and table requests keep the identifier, translation direction and any specific question", () => {
  for (const [query, expected] of [
    ["请帮我把 fig1 的图片翻译为中文", "图 1 中文翻译"],
    ["麻烦你帮我把 Table S2b 翻译成英文。", "表 S2b 英文翻译"],
    ["请解读一下 Figure 3(a) 的含义", "图 3(a) 解读"],
    ["Can you explain Fig. 4B?", "Explain Figure 4B"],
    ["请帮我解释图 2 的脑区差异", "解释图 2 的脑区差异"],
    ["你能不能帮我比较图 1 和表 2 的风险比", "比较图 1 和表 2 的风险比"],
  ] as const) {
    const old = { ...saved, title: query };
    assert.ok(needsTitlePreview(old), query);
    assert.equal(deriveDisplayTitle(old, [ask(query)]), expected);
    assert.equal(deriveDisplayTitle(saved, [ask(query), named(generic[1]!)]), expected);
    assert.equal(deriveDisplayTitle({ ...old, titleLocked: true }, [ask(query)]), query);
  }
});

const close = "对当前**论文选段**逐句精读，按步骤完成：\n1. 翻译\n2. 解释术语\n3. 说明段落作用和研究方法";
const guide = "我会上传一份研究论文 PDF，请完整阅读并理解全文，然后按要求介绍：\n数据、训练、评估、开源。";
const answer = (delta: string): ChatEvent => ({ t: "text", turn: "a", delta });

test("short titles distinguish reading tasks on the same paper and prefer explicit follow-ups", () => {
  const name = "Harbor: A benchmark for mapping coastal environments";
  const cases: [string, ChatEvent[], string][] = [
    ["请翻译图1为中文", [ask("请翻译图1为中文")], "图 1 中文翻译"],
    [close.slice(0, 30) + "…", [
      ask(close), answer("## 一、摘要逐句精读"), ask(close), ask("解释一下 fig. 1 的实验流程"),
      ask("翻译 Introduction 部分并概括各段"), ask(close), named(close),
    ], "引言精读、图 1 解读"],
    ["逐句精读", [ask(close), answer("下面开始。\n## 一、摘"), answer("要逐句精读与拆解\n正文"), named(generic[0]!)], "摘要逐句精读"],
    ["逐句精读", [ask(close), answer("已核对原文。"), answer("# 一、摘要逐句精读与拆解")], "摘要逐句精读"],
    [guide, [ask(guide), ask("数据从哪里获取？"), ask("代码开源吗？"), ask("模型是怎么训练的？"), named(guide)], "论文导读、数据与训练"],
  ];
  for (const [title, events, expected] of cases) {
    const row = { ...saved, title, titleSource: "agent" as const };
    const snapshot = structuredClone(events);
    assert.ok(needsTitlePreview(row), title);
    assert.equal(deriveDisplayTitle(row, events, name), expected + " · Harbor");
    assert.deepEqual(events, snapshot);
  }
});

test("a reading template accepts only section labels in the corresponding visible answer", () => {
  const selected: ContextChip = { ...paper, kind: "selection", label: "### 引言", text: "## 讨论" };
  const events: ChatEvent[] = [
    ask("你好"), answer("## 结论"), ask(close, [selected]),
    { t: "thought", turn: "a", delta: "## 摘要" },
    { t: "tool", id: "t", status: "done", turn: "a", kind: "read", title: "## 方法", output: "## 引言" },
    answer("文中提及摘要和相关工作。\n~~~\n## 结论\n~~~\n## 为什么要明确研究方法？\n"),
  ];
  assert.equal(deriveDisplayTitle(saved, events), "逐句精读");
  assert.equal(deriveDisplayTitle(saved, [...events, ask("补充说明"), answer("## 讨论")]), "逐句精读");
  assert.equal(deriveDisplayTitle(saved, [...events, answer("**二、Methods 方法拆解**")], "岸线评估：潮间带实测"), "方法逐句精读 · 岸线评估");
  assert.equal(deriveDisplayTitle(saved, [ask("解释波动率计算"), answer("## 摘要")]), "解释波动率计算");
  assert.equal(deriveDisplayTitle(saved, [...events, named("方法精读：为什么采用分层抽样")]), "方法精读：为什么采用分层抽样");
});

test("other long requests keep their concrete topic and useful short titles are not mistaken for prompts", () => {
  const query = "请比较两组实验的受试者筛选标准，按照如下格式回答：先给出原文，再分条说明各组的纳入条件和排除条件。";
  const expected = "比较两组实验的受试者筛选标准";
  assert.equal(localTitle([{ text: query, chips: [] }]), expected);
  assert.equal(deriveDisplayTitle({ ...saved, title: query }, [ask(query), named(query)]), expected);
  for (const title of ["方法精读：为什么采用分层抽样", "对照组实验方法精读", "机器学习中的精读策略", "How strong is the evidence…"]) {
    assert.equal(needsTitlePreview({ ...saved, title }), false, title);
  }
});

test("live questions omit template outlines and explicit names stay untouched", () => {
  const questions = [guide, guide, "有公开代码吗？"].map(text => ({ text, chips: [] }));
  assert.equal(localTitle(questions.slice(0, 1)), "论文导读");
  assert.equal(localTitle(questions), "论文导读、开源");
  assert.equal(localTitle([{ text: close, chips: [] }, { text: "翻译 Methods 部分", chips: [] }]), "方法逐句精读");
  for (const choice of [{ titleLocked: true }, { titleSource: "paper" as const }, { titleSource: "question" as const }]) {
    const row = { ...saved, ...choice, title: close };
    assert.equal(needsTitlePreview(row), false);
    assert.equal(deriveDisplayTitle(row, [ask(close), answer("## 引言")], "A new study"), close);
  }
});

test("an empty paper task from the agent leaves the reader and a more specific topic visible", async t => {
  const old = { ...saved, title: "总结论文" };
  assert.equal(deriveDisplayTitle(old, [ask("请总结一下这篇论文", [paper]), named("论文导读")]), "总结这篇论文 · Chen 等 2020");
  assert.equal(deriveDisplayTitle(old, [ask("你好", [paper]), ask("文献导读"), named("请总结论文")]), "文献导读 · Chen 等 2020");
  assert.equal(deriveDisplayTitle(old, [ask("帮我翻译图 1"), named("Figure 1 translation")]), "Figure 1 translation");
  const host = new FakeHost({ noHistory: true, speed: 0 });
  await host.setSettings({ backend: "codex" });
  const c = makeChat(host);
  t.after(() => c.dispose());
  host.sim.nextAnswer = "first";
  await c.send("请帮我把 fig1 的图片翻译为中文", [paper]);
  c.dispatch(named("总结论文"));
  assert.equal(c.saved!.title, "图 1 中文翻译");
  c.dispatch(named("图 1 中的脑区注释翻译"));
  c.dispatch(named("论文导读"));
  assert.equal(c.saved!.title, "图 1 中的脑区注释翻译");
  c.dispatch(named("Can you compare the cohorts?"));
  await c.send("下一步分析缺失值", []);
  assert.equal(c.saved!.title, "Can you compare the cohorts?");
});

test("opening and closing a generic legacy chat only changes the displayed name", async () => {
  const host = new FakeHost({ noHistory: true, speed: 0 });
  await host.appendEvent(saved, ask("请帮我概括表 3 中的效应量"));
  await host.appendEvent(saved, named(generic[2]!));
  const before = structuredClone([await host.sessions(), await host.loadEvents(saved.id)]);
  const c = makeChat(host);
  await c.load(saved);
  assert.equal(c.saved!.title, "概括表 3 中的效应量");
  await c.dispose();
  assert.deepEqual([await host.sessions(), await host.loadEvents(saved.id)], before);
  assert.equal(host.sim.prompts.length, 0);
});

test("live role titles cannot replace the question, a useful summary or a user rename", async t => {
  const host = new FakeHost({ noHistory: true, speed: 0 });
  await host.setSettings({ backend: "codex" });
  const c = makeChat(host);
  t.after(() => c.dispose());
  for (const text of ["hello", "请帮我解释风险评分算法"]) {
    host.sim.nextAnswer = "done";
    await c.send(text, []);
  }
  for (const title of generic) c.dispatch(named(title));
  assert.equal(c.saved!.title, "解释风险评分算法");
  c.dispatch(named("风险评分的权重"));
  c.dispatch(named(generic[1]!));
  assert.equal((await host.sessions())[0]!.title, "风险评分的权重");
  await c.rename(generic[2]!);
  c.dispatch(named("a better title"));
  assert.equal(c.saved!.title, generic[2]);
  assert.equal(host.sim.prompts.length, 2);
});

test("rewind derives only from retained questions and keeps the explicit paper title", async t => {
  for (const titleSource of ["agent", "paper"] as const) {
    const host = new FakeHost({ noHistory: true, speed: 0 });
    await host.setSettings({ backend: "codex", titleSource });
    const c = makeChat(host);
    t.after(() => c.dispose());
    host.sim.nextAnswer = "first";
    await c.send("请解释预测指标", [paper]);
    const first = c.saved!.title;
    host.sim.nextAnswer = "second";
    await c.send("discard this", []);
    c.dispatch(named("topic of discarded turn"));
    const last = c.tr.messages.filter(m => m.role === "user").at(-1)!;
    assert.ok(await c.rewind(last.id));
    assert.equal(c.saved!.title, first);
    assert.equal(c.saved!.agentSessionId, "");
  }
});
