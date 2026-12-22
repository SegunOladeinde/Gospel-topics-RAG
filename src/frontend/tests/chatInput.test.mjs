// Tests for src/lib/chatInput.ts. Run with `npm test`.
import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { COUNTER_FROM_CHARS, MAX_QUESTION_CHARS, TOUCH_QUERY, counterText, enterKeyHintFor, isSendKey } from "../src/lib/chatInput.ts";

const key = (over) => ({ key: "Enter", shiftKey: false, isComposing: false, keyCode: 13, ...over });

describe("isSendKey", () => {
  it("sends on Enter", () => {
    assert.equal(isSendKey(key()), true);
  });

  it("makes a new line on Shift+Enter", () => {
    assert.equal(isSendKey(key({ shiftKey: true })), false);
  });

  it("never sends while an IME is composing", () => {
    assert.equal(isSendKey(key({ isComposing: true })), false);
    assert.equal(isSendKey(key({ keyCode: 229 })), false); // composition reported via keyCode only
  });

  it("ignores other keys", () => {
    assert.equal(isSendKey(key({ key: "a", keyCode: 65 })), false);
  });

  it("keeps the computer behaviour when touch is false or not given", () => {
    assert.equal(isSendKey(key({ touch: false })), true);
    assert.equal(isSendKey(key({ touch: false, shiftKey: true })), false);
    assert.equal(isSendKey(key({ touch: false, isComposing: true })), false);
  });
});

describe("on touch devices", () => {
  it("never sends on Enter: Enter makes a new line", () => {
    assert.equal(isSendKey(key({ touch: true })), false);
    assert.equal(isSendKey(key({ touch: true, shiftKey: true })), false);
    assert.equal(isSendKey(key({ touch: true, isComposing: true })), false);
  });

  it("shows a return key on the on-screen keyboard, and send on computers", () => {
    assert.equal(enterKeyHintFor(true), "enter");
    assert.equal(enterKeyHintFor(false), "send");
  });

  it("is detected by a coarse primary pointer", () => {
    assert.equal(TOUCH_QUERY, "(pointer: coarse)");
  });
});

describe("counterText", () => {
  it("stays hidden for normal-length questions", () => {
    assert.equal(counterText(0), null);
    assert.equal(counterText(COUNTER_FROM_CHARS - 1), null);
  });

  it("appears from 1,500 characters", () => {
    assert.equal(counterText(1500), "1,500 / 2,000");
    assert.equal(counterText(MAX_QUESTION_CHARS), "2,000 / 2,000");
  });

  it("matches the backend's limit", () => {
    assert.equal(MAX_QUESTION_CHARS, 2000);
  });
});
