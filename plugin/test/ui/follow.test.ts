import { test } from "node:test";
import assert from "node:assert/strict";
import { AT_BOTTOM_PX, START, intentUp, isUpKey, pinned, readingPosition, readingTop, scrolled } from "../../src/ui/follow.ts";
import type { FeedPosition, Follow, Metrics } from "../../src/ui/follow.ts";

const CLIENT = 500;
const m = (scrollTop: number, scrollHeight = 5000): Metrics => ({ scrollTop, scrollHeight, clientHeight: CLIENT });

test("a trackpad scrolling up from the bottom while tokens stream lets go at once and is never pinned back", () => {
  let height = 5000;
  let top = height - CLIENT;
  let f: Follow = pinned(m(top, height));
  const tops: number[] = [];
  for (let i = 0; i < 30; i++) {
    f = intentUp(f, m(top, height));
    top -= 2;
    f = scrolled(f, m(top, height));
    height += 20; // a token arrived; the feed pins only while following
    if (f.on) { top = height - CLIENT; f = pinned(m(top, height)); }
    tops.push(top);
  }
  assert.equal(f.on, false);
  for (let i = 1; i < tops.length; i++) assert.ok(tops[i]! < tops[i - 1]!);
});

test("an upward scroll without a wheel (scrollbar drag) lets go even next to the bottom", () => {
  assert.equal(scrolled(pinned(m(4500)), m(4499)).on, false);
});

test("content shrinking clamps scrollTop up without letting go", () => {
  assert.equal(scrolled(pinned(m(4500, 5000)), m(4400, 4900)).on, true);
});

test("only a downward scroll reaching the bottom takes hold again", () => {
  let f = scrolled(pinned(m(4500)), m(4300));
  f = scrolled(f, m(4400));
  assert.equal(f.on, false);
  assert.equal(scrolled(f, m(4500 - AT_BOTTOM_PX)).on, true);
  assert.equal(scrolled(scrolled(pinned(m(4500)), m(4499)), m(4498)).on, false);
});

test("intent at the very top lets go of nothing; the up keys", () => {
  assert.equal(intentUp(START, m(0, 400)).on, true);
  assert.ok(isUpKey({ key: "PageUp" }) && isUpKey({ key: " ", shiftKey: true }) && !isUpKey({ key: " " }));
});

test("capture accounts for a scroll that has not dispatched yet and a hidden history view", () => {
  const f = pinned(m(4500));
  assert.deepEqual(readingPosition(f, m(4499)), { bottom: false, top: 4499 });
  const position = readingPosition(f, m(1300));
  assert.deepEqual(position, { bottom: false, top: 1300 });
  position.anchor = { id: "q2", offset: 13 };
  const hidden = { scrollTop: 0, scrollHeight: 0, clientHeight: 0 };
  assert.deepEqual(readingPosition(f, hidden, position), position);
  assert.deepEqual(readingPosition(scrolled(f, m(1300)), hidden), { bottom: false, top: 1300 });
});

test("a reader at the bottom follows background answers, one reading earlier messages does not", () => {
  const f = pinned(m(4500));
  const bottom = readingPosition(f, m(4500));
  const middle = readingPosition(f, m(2200));
  const taller = m(0, 8000);
  assert.equal(readingTop(bottom, taller), 7500);
  assert.equal(readingTop(middle, taller), 2200);
  assert.equal(readingTop(readingPosition(pinned(m(0, 500)), m(0, 500)), taller), 7500);
});

test("after reflow use the same paragraph, or its message, then the original pixel position", () => {
  const p: FeedPosition = {
    bottom: false, top: 2100,
    anchor: { id: "a3", offset: -300, block: { index: 2, offset: -30 } },
  };
  assert.equal(readingTop(p, m(0), 1800, 2070), 2100);
  assert.equal(readingTop(p, m(0), 2200, 2870), 2900);
  assert.equal(readingTop(p, m(0), 2200), 2500);
  assert.equal(readingTop(p, m(0)), 2100);
  assert.equal(readingTop(p, m(0, 700), 300), 200);
  assert.equal(readingTop(p, m(0), 2200, 2870), 2900);
  assert.equal(readingTop({ ...p, anchor: { id: "q", offset: 20 } }, m(0), 12), 0);
});
