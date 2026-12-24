// Tests for src/lib/admin.ts. Run with `npm test` (node --test; Node strips
// the TypeScript types itself, so no test framework is needed).
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { describe, it } from "node:test";

import {
  GUEST,
  buildBackendHeaders,
  clientIp,
  constantTimeEqual,
  callerFor,
  isAdminUser,
  parseAdminEmails,
  safeNextPath,
  verifiedEmail,
} from "../src/lib/admin.ts";

// Supabase users: email_confirmed_at is set once the address is proven.
const verified = (email, id = "8f2c-uuid") => ({ id, email, email_confirmed_at: "2026-12-22T10:00:00Z" });
const unverified = (email, id = "8f2c-uuid") => ({ id, email, email_confirmed_at: null });
const sha256 = (text) => createHash("sha256").update(text).digest("hex");

describe("parseAdminEmails", () => {
  it("trims, lowercases and drops blanks", () => {
    assert.deepEqual(
      [...parseAdminEmails(" Admin@Example.com, ,other@example.com,, ")],
      ["admin@example.com", "other@example.com"]
    );
  });

  it("is empty when unset or blank", () => {
    assert.equal(parseAdminEmails(undefined).size, 0);
    assert.equal(parseAdminEmails("").size, 0);
    assert.equal(parseAdminEmails(" , ").size, 0);
  });
});

describe("isAdminUser", () => {
  const env = "admin@example.com, second@example.com";

  it("is true for a verified email in ADMIN_EMAILS, case-insensitively", () => {
    assert.equal(isAdminUser(verified("Admin@Example.COM"), env), true);
    assert.equal(isAdminUser(verified("second@example.com"), env), true);
  });

  it("is false for an unverified matching email", () => {
    assert.equal(isAdminUser(unverified("admin@example.com"), env), false);
    assert.equal(isAdminUser({ id: "u", email: "admin@example.com" }, env), false);
  });

  it("is false for a verified email that isn't listed", () => {
    assert.equal(isAdminUser(verified("someone@example.com"), env), false);
  });

  it("makes nobody admin when ADMIN_EMAILS is empty or unset", () => {
    for (const empty of [undefined, "", "  ", ","]) {
      assert.equal(isAdminUser(verified("admin@example.com"), empty), false);
    }
  });

  it("is false with no signed-in user", () => {
    assert.equal(isAdminUser(null, env), false);
    assert.equal(isAdminUser(undefined, env), false);
  });
});

describe("callerFor (who the backend is told is asking)", () => {
  const env = "admin@example.com";

  it("is a guest when nobody is signed in, or after signing out", () => {
    assert.deepEqual(callerFor(null, env, sha256), GUEST);
    assert.deepEqual(callerFor(undefined, env, sha256), GUEST);
  });

  it("is the Supabase user id once signed in, with the verified email's fingerprint", () => {
    assert.deepEqual(callerFor(verified("Me@Example.com", "user-uuid"), env, sha256), {
      userId: "user-uuid",
      isAdmin: false,
      emailSha256: sha256("me@example.com"),
    });
  });

  it("marks a verified ADMIN_EMAILS user as admin", () => {
    assert.equal(callerFor(verified("admin@example.com"), env, sha256).isAdmin, true);
  });

  it("gives an unverified email no admin role and no fingerprint (nothing to relink)", () => {
    const caller = callerFor(unverified("admin@example.com", "u2"), env, sha256);
    assert.deepEqual(caller, { userId: "u2", isAdmin: false, emailSha256: null });
  });

  it("verifiedEmail lowercases and needs a confirmation", () => {
    assert.equal(verifiedEmail(verified(" Me@X.COM ")), "me@x.com");
    assert.equal(verifiedEmail(unverified("me@x.com")), null);
  });
});

describe("safeNextPath (after the sign-in link)", () => {
  it("keeps paths on this site", () => {
    assert.equal(safeNextPath("/"), "/");
    assert.equal(safeNextPath("/privacy"), "/privacy");
  });

  it("refuses other sites and odd values", () => {
    for (const bad of ["https://evil.example", "//evil.example", "/\\evil.example", "evil", "", null, undefined]) {
      assert.equal(safeNextPath(bad), "/");
    }
  });
});

describe("buildBackendHeaders", () => {
  const spoofed = () =>
    new Headers({
      "x-user-role": "admin",
      "x-user-id": "someone_else",
      "x-api-key": "browser-supplied",
      "x-forwarded-for": "203.0.113.7",
      "x-user-email-sha256": "f".repeat(64),
    });

  it("ignores a spoofed X-User-Role from the browser", () => {
    const headers = buildBackendHeaders(spoofed(), { apiKey: "server-key", userId: "user_1", isAdmin: false });
    assert.equal(
      Object.keys(headers).some((name) => name.toLowerCase() === "x-user-role"),
      false
    );
  });

  it("never forwards the browser's user id or API key", () => {
    const headers = buildBackendHeaders(spoofed(), { apiKey: "server-key", userId: null, isAdmin: false });
    assert.equal(headers["X-API-Key"], "server-key");
    assert.equal(headers["X-User-Id"], "");
    assert.equal(headers["X-Forwarded-For"], "203.0.113.7");
  });

  it("never forwards the browser's email fingerprint", () => {
    const headers = buildBackendHeaders(spoofed(), { apiKey: "k", userId: null, isAdmin: false });
    assert.equal(
      Object.keys(headers).some((name) => name.toLowerCase() === "x-user-email-sha256"),
      false
    );
  });

  it("sends the server's fingerprint only for a signed-in user", () => {
    const signedIn = buildBackendHeaders(new Headers(), { apiKey: "k", userId: "u", isAdmin: false, emailSha256: "abc" });
    assert.equal(signedIn["X-User-Email-Sha256"], "abc");
    const guest = buildBackendHeaders(new Headers(), { apiKey: "k", userId: null, isAdmin: false, emailSha256: "abc" });
    assert.equal(guest["X-User-Email-Sha256"], undefined);
  });

  it("sets X-User-Role: admin only when the server decided so", () => {
    const headers = buildBackendHeaders(new Headers(), { apiKey: "k", userId: "user_1", isAdmin: true });
    assert.equal(headers["X-User-Role"], "admin");
  });

  it("never marks a signed-out request as admin", () => {
    const headers = buildBackendHeaders(new Headers(), { apiKey: "k", userId: null, isAdmin: true });
    assert.equal(headers["X-User-Role"], undefined);
  });

  it("falls back to x-real-ip, then unknown-ip", () => {
    assert.equal(
      buildBackendHeaders(new Headers({ "x-real-ip": "198.51.100.1" }), { apiKey: "k", userId: null, isAdmin: false })[
        "X-Forwarded-For"
      ],
      "198.51.100.1"
    );
    assert.equal(
      buildBackendHeaders(new Headers(), { apiKey: "k", userId: null, isAdmin: false })["X-Forwarded-For"],
      "unknown-ip"
    );
  });
});

describe("mirror client IP", () => {
  const SECRET = "test-mirror-secret-0123456789abcdef";
  const fromMirror = (extra = {}) =>
    new Headers({
      "x-forwarded-for": "172.70.1.1",
      "x-mirror-client-ip": "102.89.4.20",
      "x-mirror-secret": SECRET,
      ...extra,
    });
  const options = { apiKey: "k", userId: null, isAdmin: false, mirrorSecret: SECRET };

  it("uses the visitor's real IP when the mirror secret matches", () => {
    assert.equal(buildBackendHeaders(fromMirror(), options)["X-Forwarded-For"], "102.89.4.20");
  });

  it("ignores a spoofed client IP sent without the secret", () => {
    const headers = new Headers({ "x-forwarded-for": "203.0.113.7", "x-mirror-client-ip": "198.51.100.9" });
    assert.equal(buildBackendHeaders(headers, options)["X-Forwarded-For"], "203.0.113.7");
  });

  it("ignores a client IP sent with the wrong secret", () => {
    const headers = fromMirror({ "x-mirror-secret": SECRET.slice(0, -1) + "x" });
    assert.equal(buildBackendHeaders(headers, options)["X-Forwarded-For"], "172.70.1.1");
    assert.equal(clientIp(fromMirror({ "x-mirror-secret": SECRET + "extra" }), SECRET), "172.70.1.1");
  });

  it("ignores the mirror headers when no secret is configured", () => {
    assert.equal(clientIp(fromMirror(), undefined), "172.70.1.1");
    assert.equal(clientIp(fromMirror({ "x-mirror-secret": "" }), ""), "172.70.1.1");
  });

  it("compares secrets exactly", () => {
    assert.equal(constantTimeEqual("abc", "abc"), true);
    assert.equal(constantTimeEqual("abc", "abd"), false);
    assert.equal(constantTimeEqual("abc", "abcd"), false);
    assert.equal(constantTimeEqual("", "a"), false);
  });
});
