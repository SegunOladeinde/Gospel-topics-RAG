// Rules for the chat input box. Pure (no React) so tests/chatInput.test.mjs
// can run them with plain `node --test`.

// Same limit as MAX_QUESTION_CHARS in src/backend/main.py.
export const MAX_QUESTION_CHARS = 2000;
// The character counter only appears once a question gets long.
export const COUNTER_FROM_CHARS = 1500;

interface KeyInfo {
  key: string;
  shiftKey: boolean;
  // True while an IME (e.g. Japanese, Chinese, Korean input) is composing a
  // character; Enter then confirms the character rather than sending.
  isComposing: boolean;
  // Some browsers report composition only via keyCode 229.
  keyCode: number;
  // A phone or tablet (coarse primary pointer, on-screen keyboard): its
  // keyboard has no Shift+Enter, so Enter must make the new line there.
  touch?: boolean;
}

// The media query for touch devices: the primary pointer is a finger. A laptop
// with a touchscreen still has a fine primary pointer (its trackpad or mouse).
export const TOUCH_QUERY = "(pointer: coarse)";

// On computers Enter sends, and Shift+Enter (or Enter while an IME is
// composing) makes a new line. On touch devices Enter always makes a new
// line; the send button sends.
export function isSendKey({ key, shiftKey, isComposing, keyCode, touch = false }: KeyInfo): boolean {
  return key === "Enter" && !touch && !shiftKey && !isComposing && keyCode !== 229;
}

// The label of the on-screen keyboard's Enter key: a return key on touch
// devices (Enter makes a new line there), "send" elsewhere.
export function enterKeyHintFor(touch: boolean): "enter" | "send" {
  return touch ? "enter" : "send";
}

// "1,612 / 2,000" once the question is long enough to need it, else null.
export function counterText(length: number): string | null {
  if (length < COUNTER_FROM_CHARS) return null;
  return `${length.toLocaleString("en-US")} / ${MAX_QUESTION_CHARS.toLocaleString("en-US")}`;
}
