import { test } from "node:test";
import assert from "node:assert/strict";
import { lexBlocks, mdToTree, openLinkAt, openMathAt, settledBlock } from "../../src/ui/markdown.ts";

const lastBlock = (src: string) => lexBlocks(src).filter((t) => t.type !== "space").at(-1)!;
const shown = (src: string) => settledBlock(lastBlock(src)).map((t) => t.raw).join("").trimEnd();

test("openMathAt finds the formula that has not closed yet, and nothing else", () => {
  assert.equal(openMathAt("so the gap is $$\\Delta = \\ln"), 14);
  assert.equal(openMathAt("$$\\frac{1}{n}\\sum"), 0);
  assert.equal(openMathAt("see \\[x^2 + "), 4);
  assert.equal(openMathAt("and \\(a + "), 4);
  assert.equal(openMathAt("the ratio $R = c_w"), 10);
  // closed ones, money, escapes and code are not open formulas
  assert.equal(openMathAt("closed $$x$$ and $y$ and \\[z\\] and \\(w\\)."), -1);
  assert.equal(openMathAt("costs $5 or $10 today"), -1);
  assert.equal(openMathAt("five \\$ signs \\$x"), -1);
  assert.equal(openMathAt("run `echo $HOME` and ``a $b``"), -1);
  assert.equal(openMathAt("an open code span `echo $PATH"), -1);
  assert.equal(openMathAt("a $ alone"), -1, "a $ before a space opens nothing");
  assert.equal(openMathAt("$x\n\nnext paragraph"), -1, "a blank line ends an inline $");
  assert.equal(openMathAt("after $a$ comes $$b"), 16);
});

test("settledBlock: the streaming block stops before an open formula, a math fence or a bare table header", () => {
  assert.equal(shown("Intro.\n\nThe gap is $\\Delta = \\ln(1"), "The gap is");
  assert.equal(shown("Intro.\n\n$$\\hat\\tau = \\frac{1}"), "", "a display block shows nothing until it closes");
  assert.equal(shown("Intro.\n\n$$\\hat\\tau$$"), "$$\\hat\\tau$$", "closed: shown");
  assert.equal(shown("- one\n- two with \\(x"), "- one\n- two with", "a list keeps its items");
  assert.equal(shown("```math\n\\int_0^1"), "");
  assert.equal(shown("```math\n\\int_0^1\n```"), "```math\n\\int_0^1\n```");
  assert.equal(shown("```bash\necho $HOME"), "```bash\necho $HOME", "code is code");
  assert.equal(shown("| Study | Ratio |"), "", "a header row waits for its table");
  assert.equal(shown("| Study | Ratio |\n|---|---|\n| A | 1 |"), "| Study | Ratio |\n|---|---|\n| A | 1 |");
  assert.equal(shown("Costs $5 and"), "Costs $5 and");
  assert.equal(shown("Water is H<sub>2"), "Water is H", "a formatting tag waits for its closing tag");
  assert.equal(shown("<span style=\"color: red\">a <u>b</u>"), "");
  assert.equal(shown("H<sub>2</sub>O"), "H<sub>2</sub>O");
});

test("an unfinished display stays one live block across Markdown heading and list markers", () => {
  const matrix = "\\begin{pmatrix}1&1\\\\1&0\\end{pmatrix}";
  for (const [left, right] of [["$$", "$$"], ["\\[", "\\]"]] as const) {
    const body = [matrix, "=", matrix, "+", matrix, "-", matrix].join("\n");
    const display = [left, body, right].join("\n");
    // MdView re-lexes only the final block on each append. No part of the
    // display can become a finished heading or list before its delimiter.
    for (let n = left.length; n < display.length; n++) {
      const partial = display.slice(0, n);
      const blocks = lexBlocks(partial, true);
      assert.equal(blocks.length, 1, partial);
      assert.equal(blocks[0]!.raw, partial);
      assert.deepEqual(settledBlock(blocks[0]!), [], partial);
    }
    for (const separator of ["\n", "\n\n"]) {
      const text = "Example" + separator + display + "\n\nEnd";
      assert.deepEqual(lexBlocks(text).filter(t => t.type !== "space").map(t => t.type), ["paragraph", "mathBlock", "paragraph"]);
      assert.deepEqual(mdToTree(text)[1], {tag: "math", attrs: {display: "1"}, kids: [body]});
    }
  }
  assert.equal(lexBlocks("Actual heading\n===")[0]?.type, "heading");
  assert.equal(lexBlocks("Heading with $$x$$\n---")[0]?.type, "heading");
  assert.equal(lexBlocks("~~~\n$$\na\n=\nb\n$$\n~~~", true)[0]?.type, "code");
  assert.equal(lexBlocks("$$\nunfinished\n\n# Next").at(-1)?.type, "heading");
});

test("openLinkAt finds the link that has not finished arriving, and nothing else", () => {
  const url = "zotero://open-pdf/library/items/ABCD1234?page=4&quote=addi";
  assert.equal(openLinkAt(`grow large [p.4](${url}`), 11);
  assert.equal(openLinkAt("grow large [p.4"), 11);
  assert.equal(openLinkAt("see [Vaswani et al. 2017"), 4);
  assert.equal(openLinkAt(`grow large [p.4](${url}) and more`), -1);
  assert.equal(openLinkAt("a [link](https://x.org/a_(b)) done"), -1);
  assert.equal(openLinkAt("a [link](https://x.org/a_(b"), 2);
  assert.equal(openLinkAt("refs [3] and [4] are older"), -1);
  assert.equal(openLinkAt("code `a[i` stays"), -1);
  assert.equal(openLinkAt("an escaped \\[ bracket"), -1);
  assert.equal(openLinkAt("[" + "x".repeat(100)), -1, "a long unclosed [ is text, not a label");
});

test("a citation is not shown as raw markdown while it streams", () => {
  assert.equal(shown("The products grow large [p.4](zotero://open-pdf/library/items/AB?page=4&quote=the%20dot"), "The products grow large");
  assert.equal(shown("The products grow large [p.4"), "The products grow large");
  assert.equal(shown("The products grow large [p.4](zotero://open-pdf/library/items/AB?page=4)."), "The products grow large [p.4](zotero://open-pdf/library/items/AB?page=4).");
});

test("settledBlock: a callout grows as it arrives, never with its kind, an open formula or an open reference as raw text", () => {
  assert.equal(shown("> [!defin"), "");
  assert.equal(shown("> [!definition] Title\n> A map $T: X"), "> [!definition] Title\n> A map");
  assert.equal(shown("\\begin{definition}[Sca"), "\\begin{definition}");
  assert.equal(shown("\\begin{theorem}\\label{thm:b}\nIt holds.\n\nBy \\ref{thm"), "\\begin{theorem}\\label{thm:b}\nIt holds.\n\nBy");
  assert.equal(shown("\\begin{align}\na &= b"), "");
  assert.ok(!JSON.stringify(mdToTree("\\begin{lemma}\nIt holds.\n\\end{le")).includes("end")); // the closing tag arriving is not text
  assert.equal(shown("so \\ref{def:x"), "so");
  assert.equal(shown("so \\ref{def:x} then"), "so \\ref{def:x} then");
});
