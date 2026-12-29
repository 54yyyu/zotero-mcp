import { isPromptEchoTitle } from "../agent/brief.ts";
import { t } from "../i18n.ts";
import type { ChatEvent, ChipSummary, SavedSession } from "../types.ts";
import { cleanTitle } from "./dom.ts";

type Question = { text: string; chips: readonly ChipSummary[] };

// A role description can arrive long after a good title. Only drop it when
// the whole name describes the assistant, leaving specific Zotero tasks alone.
function role(name: string): boolean {
  if (isPromptEchoTitle(name) || /^you run in a zotero side panel/i.test(name)) return true;
  if (!/zotero|assistan(?:t|ce)|助手|助理|智能体|智慧助理/i.test(name)) return false;
  return !name.toLowerCase()
    .replace(/\b(?:the|a|an|and|for|of|in|your|my|user|s|as|with|to|zotero|ai|library|paper|papers|research|academic|literature|reading|reader|side|panel|sidebar|assistant|assistance|helper|agent|configuration|config|setup|set|up|settings|role|guide)\b/g, "")
    .replace(/(?:文献|文獻|论文|論文|科研|学术|學術|资料|資料|阅读|閱讀|研究|侧边栏|側邊欄|侧栏|面板|助手|助理|智能体|配置|设置|設定|设定|角色|库|庫|的|与|與|和)/g, "")
    .replace(/[\s\p{P}\p{S}]/gu, "");
}

const vague = /^(?:hi|hello|hey|test|ok|thanks?|你好|您好|在吗|测试|谢谢|继续|[0-9]+|new (?:chat|session|conversation)|untitled(?: chat)?|新对话|未命名)[\s.!?。！？]*$/i;

function bounded(text: string, n: number): string {
  return cleanTitle(text, n).replace(/[\ud800-\udbff]…$/, "…");
}

const paperTask = /^(?:(?:简要|详细)?(?:总结|概括|解读|翻译|分析|概述|导读)(?:一下)?(?:这篇)?(?:文章|论文|文献|全文)?|(?:论文|文献|文章)(?:导读|概述|翻译|总结|解读)|(?:short |detailed |paper )?summary|(?:summari[sz]e|translate|explain)(?: (?:the |this )?(?:paper|article|this))?)[。.!！?？]*$/i;

function request(text: string): string {
  const task = text.replace(/^(?:(?:你好|您好|请问|请[你您]?|麻烦[你您]?|[你您]?(?:可以|能不能|能否|可不可以)|[你您]?[帮给为]我|帮忙|我想知道|我想请你|我需要你|我希望你|please\b|(?:could|can|would) you\b|help me\b)[，,：:！!\s]*)+/i, "");
  return (task || text).replace(/^(解释|介绍|总结|分析|翻译|比较|梳理|概括|说明|讲解)一下/, "$1");
}

const figure = /(\bfig(?:ure)?|\btab(?:le)?|图|圖|表)\s*[.．]?\s*(S?\d+(?:[.-]\d+)*(?:[a-z]|\([a-z]\))?|[一二三四五六七八九十]+)/i;

// Only collapse a single figure/table request. Comparisons, panel-specific
// questions and more detailed topics keep the user's own wording.
function figureTask(text: string, asSubtopic = false): string | undefined {
  const ref = figure.exec(text);
  if (!ref) return;
  const translate = /翻译|翻譯|译成|译为|汉化|中文版|translat/i.test(text);
  const explain = /解释|解读|说明|分析|讲解|含义|什么意思|explain|interpret/i.test(text);
  if (translate === explain) return;
  const other = text.replace(ref[0], "").replace(/翻译|翻譯|译成|译为|汉化|解释|解读|说明|分析|讲解|含义|什么意思|中文|英文|英语|汉语|一下|一张|一个|生成|输出|给出|原版|原图|图片|图像|表格|版本|[的将把后成为版]|(?:the|a|of|into|in|to|chinese|english|translate|translation|explain|interpret)\b|[\p{P}\s]/giu, "");
  if (other && (!asSubtopic || figure.test(other))) return;
  const table = /表|tab/i.test(ref[1]!);
  const zh = /中文|汉语|汉化|chinese/i.test(text);
  const en = /英文|英语|english/i.test(text);
  if (/[\u3400-\u9fff]/.test(text)) {
    const task = explain ? "解读" : zh ? "中文翻译" : en ? "英文翻译" : "翻译";
    return (table ? "表 " : "图 ") + ref[2] + " " + task;
  }
  const subject = (table ? "Table " : "Figure ") + ref[2];
  return explain ? "Explain " + subject : "Translate " + subject + (zh ? " into Chinese" : en ? " into English" : "");
}

// Inspect the request at the beginning, not a numbered list of reporting
// requirements (which often mentions every section and experiment).
function lead(text: string): string {
  return text.trim().slice(0, 180).replace(/[*_#\x60]/g, "").split(/[。！？；;\n：:]/, 1)[0]!.trim();
}

const guide = /^(?:论文|文献|文章|全文)导读$/;

function reading(text: string): "close" | "guide" | undefined {
  if (isPromptEchoTitle(text)) return;
  const line = request(lead(text));
  if (/逐[句段行](?:地)?(?:精读|解读|分析|拆解|讲解|阅读)|精读/.test(line) &&
      /论文|文章|文献|全文|文本|选段|这段|选中|^逐[句段行]|^精读$|步骤|要求/.test(line)) return "close";
  if (guide.test(line) ||
      /(?:论文|文章|文献|全文|PDF)/i.test(line) && /通读|完整阅读|仔细阅读|全面解读|阅读全文|读懂全文|理解全文/i.test(line)) return "guide";
}

// Recognize a clipped prompt or a bare task, but preserve specific summaries
// such as "方法精读：为什么采用分层抽样".
function genericReading(text: string): boolean {
  return /^(?:学术|科研)?(?:论文|文献|文章|全文)?(?:逐[句段])?(?:精读|导读|解读|拆解)(?:与拆解)?(?: · .*)?$/.test(text) ||
    !!reading(text) && /^(?:请|将|把|对)|步骤|要求|文本|上传|…|[*#\n]/.test(text);
}

// Other long prompts often have a self-contained request before a checklist.
function beforeInstructions(text: string): string | undefined {
  if (text.length < 40) return;
  const first = text.slice(0, 160).split(/[。；\n，,:：]\s*(?=(?:请)?(?:按|依照|遵循|要求|格式|注意|步骤|具体|[1一][.、．]))/, 2);
  if (first.length < 2) return;
  const task = request(first[0]!.replace(/\*\*/g, "").trim());
  if (task.length >= 4 && task.length < 48) return task;
}

const sections: [RegExp, string][] = [
  [/摘要|\babstract\b/i, "摘要"], [/引言|绪论|前言|\bintroduction\b/i, "引言"],
  [/相关工作|\brelated work\b/i, "相关工作"], [/研究方法|方法(?:部分|逐|精读|$)|\bmethod(?:s|ology)?\b/i, "方法"],
  [/实验结果|结果(?:部分|逐|精读|$)|\bresults?\b/i, "结果"], [/讨论|\bdiscussion\b/i, "讨论"], [/结论|\bconclusions?\b/i, "结论"],
];
const section = (text: string, heading = false) => sections.find(([pattern]) =>
  heading ? text.search(pattern) === 0 : pattern.test(text))?.[1];

/** Read only a short prefix of this answer. A heading can select a known
 * section label, but none of the answer text is copied into a title. */
function answerSection(events: readonly ChatEvent[], question: Question): string | undefined {
  const start = events.findIndex(ev => ev === question);
  if (start < 0) return;
  let answer = "";
  for (let i = start + 1; i < events.length && answer.length < 4096; i++) {
    const ev = events[i]!;
    if (ev.t === "user" || ev.t === "turn_end") break;
    if (ev.t === "text") answer += ev.delta.slice(0, 4096 - answer.length);
  }
  let code = false;
  // Some providers stream a progress sentence immediately before the first heading.
  for (const line of answer.split(/\n|(?<=[。！？.!?])(?=#{1,6}\s)/)) {
    if (/^\s*(?:\x60{3}|~~~)/.test(line)) code = !code;
    if (code || !/^\s*(?:#{1,6}\s*|\*\*|__|[一二三四五六七八九十\d]+[.．、)）])/.test(line)) continue;
    const heading = line.slice(0, 80).replace(/^[\s#*_一二三四五六七八九十\d.．、)）]+/, "");
    const name = section(heading, true);
    if (name) return name;
  }
}

function readingTitle(kind: "close" | "guide", questions: readonly Question[], events: readonly ChatEvent[]): string {
  const first = lead(questions[0]!.text);
  if (kind === "close") {
    let part: string | undefined;
    let illustration: string | undefined;
    for (const q of questions) {
      const line = lead(q.text);
      if (/精读|逐[句段行]|翻译|概括|解读|解释|部分|章节/.test(line)) part ||= section(line);
      illustration ||= figureTask(line, true);
    }
    part ||= answerSection(events, questions[0]!);
    const detail = !illustration ? first.match(/逐[句段行]/)?.[0] ?? "" : "";
    const task = (part ?? "") + detail + "精读";
    return illustration ? task + "、" + illustration : task;
  }
  // Only count follow-up questions. Topics in the initial instructions may
  // describe a desired outline, not the reader's actual interests.
  const followUps = questions.slice(1).filter(q => !reading(q.text)).map(q => q.text.slice(0, 180)).join("\n");
  const topics = [
    /数据|样本来源|\bdata(?:sets?)?\b/i.test(followUps) && "数据",
    /训练|微调|\btrain(?:ing|ed)?\b/i.test(followUps) && "训练",
    /开源|公开代码|代码公开|\bgithub\b|open[ -]source/i.test(followUps) && "开源",
    /基线|评测|评估|\bbenchmark/i.test(followUps) && "评测",
  ].filter(Boolean).slice(0, 2);
  const name = guide.test(first) ? first : "论文导读";
  return topics.length ? name + "、" + topics.join("与") : name;
}

export function agentTitle(text: string): string {
  const name = bounded(text, 120);
  const task = request(name);
  if (role(name) || vague.test(name) || paperTask.test(task) || genericReading(name) || beforeInstructions(text) ||
      name === t("history.untitled") || name === t("common.newChat")) return "";
  // Only shorten a verbose request echoed by the provider. Preserve a real
  // title like "Figure 1 translation" as supplied, including its wording.
  return task === name ? name : figureTask(task) ?? name;
}

export function needsTitlePreview(saved: SavedSession): boolean {
  if (saved.titleLocked || (saved.titleSource ?? "agent") !== "agent") return false;
  const name = agentTitle(saved.title);
  return !name || name !== saved.title || request(name) !== name;
}

function topic(text: string): string {
  const cleaned = text.trim();
  for (const id of ["detailed", "short", "hypotheses", "compare"] as const) {
    if (cleaned === t(`prompt.${id}.text`)) return t(`prompt.${id}.title`);
  }
  const line = beforeInstructions(cleaned) ?? request(cleaned);
  return figureTask(line) ?? bounded(line, 60);
}

function summarize(questions: readonly Question[], events: readonly ChatEvent[], paperTitle?: string): string {
  const short = bounded(paperTitle ?? "", 120).split(/[:：]|\s[—–]\s/, 1)[0]!.trim();
  const paper = short.length <= 24 && !/[\\/]/.test(paperTitle ?? "") ? short : "";
  let fallback = "";
  let source = "";
  for (const [index, q] of questions.entries()) {
    // Context that was already shown is omitted from later user events.
    const label = q.chips.find(c => c.kind === "reader" || c.kind === "item")?.label;
    if (label) source = bounded(label, 40);
    const kind = reading(q.text);
    const title = kind ? readingTitle(kind, questions.slice(index), events) : topic(q.text);
    if (!title || role(title) || vague.test(title)) {
      fallback ||= source || (role(title) ? "" : title);
      continue;
    }
    const suffix = paper || (paperTask.test(title) ? source : "");
    if (suffix && !title.includes(suffix) && title.length + suffix.length <= 57) return title + " · " + suffix;
    return title;
  }
  return fallback || t("history.untitled");
}

/** Live and rewound chats can name themselves from submitted questions alone. */
export function localTitle(questions: readonly Question[]): string {
  return summarize(questions, []);
}

/** A lazy display-only projection. Never rename the indexed record when looking at old chats. */
export function deriveDisplayTitle(saved: SavedSession, events: readonly ChatEvent[], paperTitle?: string): string {
  if (!needsTitlePreview(saved)) return saved.title;
  const questions: Question[] = [];
  for (let i = events.length - 1; i >= 0; i--) {
    const ev = events[i]!;
    if (ev.t === "session_title") {
      const name = agentTitle(ev.title);
      if (name) return name;
    } else if (ev.t === "user") questions.push(ev);
  }
  if (!questions.length && (saved.title === t("common.newChat") || paperTask.test(saved.title))) return saved.title;
  if (!questions.length && agentTitle(saved.title)) return topic(saved.title);
  return summarize(questions.reverse(), events, paperTitle);
}
