import assert from "node:assert/strict";
import { test } from "node:test";

import { replaceStream, rewriteCookie, rewriteText, upstreamHeaders } from "../public/_worker.js";

const FROM = "https://gospel-topics-rag.vercel.app";
const HOST = "gospel-topics-rag.vercel.app";
const TO = "https://gospel-study-companion.pages.dev";
const TO_HOST = "gospel-study-companion.pages.dev";

async function run(chunks) {
  const out = [];
  const stream = new ReadableStream({
    start(c) {
      for (const chunk of chunks) c.enqueue(chunk);
      c.close();
    },
  }).pipeThrough(replaceStream(FROM, TO, HOST, TO_HOST));
  for await (const piece of stream) out.push(piece);
  return out;
}

test("rewrites a link split across chunks", async () => {
  const text = `<a href="${FROM}/about">About</a> and ${HOST} again. ` + "x".repeat(100);
  for (let size = 1; size < 40; size += 3) {
    const chunks = [];
    for (let i = 0; i < text.length; i += size) chunks.push(text.slice(i, i + size));
    const result = (await run(chunks)).join("");
    assert.equal(result, `<a href="${TO}/about">About</a> and ${TO_HOST} again. ` + "x".repeat(100));
  }
});

test("passes text on before the stream ends", async () => {
  const pieces = await run(["a".repeat(200), "b".repeat(200)]);
  assert.ok(pieces.length >= 2, "output arrived in more than one piece");
  assert.ok(pieces[0].length > 100);
});

test("rewrites a redirect location", () => {
  assert.equal(rewriteText(`${FROM}/?sign_in=failed`, TO, TO_HOST), `${TO}/?sign_in=failed`);
  assert.equal(rewriteText("/relative", TO, TO_HOST), "/relative");
});

test("drops a cookie domain naming the Vercel host only", () => {
  assert.equal(rewriteCookie(`a=1; Path=/; Domain=${HOST}; Secure`), "a=1; Path=/; Secure");
  assert.equal(rewriteCookie("a=1; Path=/; HttpOnly"), "a=1; Path=/; HttpOnly");
});

test("sends the visitor's IP with the secret and drops their own X-Mirror headers", () => {
  const out = upstreamHeaders(
    new Headers({
      "cf-connecting-ip": "102.89.4.20",
      "x-mirror-client-ip": "198.51.100.9",
      "x-mirror-secret": "guess",
      "x-mirror-other": "1",
      origin: TO,
      referer: TO + "/about",
    }),
    TO,
    "the-secret",
  );
  assert.equal(out.get("x-mirror-client-ip"), "102.89.4.20");
  assert.equal(out.get("x-mirror-secret"), "the-secret");
  assert.equal(out.get("x-mirror-other"), null);
  assert.equal(out.get("origin"), FROM);
  assert.equal(out.get("referer"), FROM + "/about");
});

test("sends no X-Mirror headers without a secret", () => {
  const out = upstreamHeaders(new Headers({ "cf-connecting-ip": "102.89.4.20", "x-mirror-secret": "guess" }), TO, undefined);
  assert.equal(out.get("x-mirror-client-ip"), null);
  assert.equal(out.get("x-mirror-secret"), null);
});
