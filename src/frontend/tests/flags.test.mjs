// Tests for src/lib/flags.ts. Run with `npm test`.
import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { flagOn } from "../src/lib/flags.ts";

describe("flagOn (NEXT_PUBLIC_EMAIL_SIGNIN_ENABLED)", () => {
  it("is off when unset or blank: email sign-in hidden by default", () => {
    assert.equal(flagOn(undefined), false);
    assert.equal(flagOn(""), false);
    assert.equal(flagOn("  "), false);
  });

  it("is on for true, 1, yes or on, in any case", () => {
    for (const value of ["true", "TRUE", " True ", "1", "yes", "on"]) assert.equal(flagOn(value), true, value);
  });

  it("stays off for anything else", () => {
    for (const value of ["false", "0", "no", "off", "enabled", "tru"]) assert.equal(flagOn(value), false, value);
  });
});
