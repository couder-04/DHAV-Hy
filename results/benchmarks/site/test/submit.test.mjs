import test from "node:test";
import assert from "node:assert/strict";
import { POST as submit } from "../api/submit.js";
import { GET as status } from "../api/sync-status.js";

const post = (body) => new Request("https://lb.example/api/submit", { method: "POST", body: JSON.stringify(body) });

test("submit: refuses without a configured or correct password, never starts the script", async () => {
  delete process.env.SUBMIT_PASSWORD;
  assert.equal((await submit(post({ password: "x" }))).status, 500);
  process.env.SUBMIT_PASSWORD = "right-pw";
  assert.equal((await submit(post({ password: "wrong" }))).status, 403);
  assert.equal((await submit(post({}))).status, 403);
  assert.equal((await submit(new Request("https://lb.example/api/submit", { method: "POST", body: "nope" }))).status, 400);
});

test("sync-status: missing files give nulls", async () => {
  process.env.XTERRA_STATE = "/nonexistent-xterra-state";
  assert.deepEqual(await status().json(), { sync: null, submit: null });
});
