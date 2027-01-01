// Run only against the local fixture API. Its replay ignores the uploaded bytes.
import { writeFile } from "node:fs/promises";
const url = "http://127.0.0.1:18593/investigations";
const form = new FormData();
form.set("file", new Blob(["fixture"]), "fixture");
const response = await fetch(url, { method: "POST", body: form });
if (!response.ok || response.headers.get("X-Origin-Fixture") !== "true")
  throw Error("Expected fixture API");
const run = url + "/" + (await response.json()).id;
const stream = await (await fetch(run + "/events")).text();
const events = stream
  .split("\n")
  .filter((line) => line.startsWith("data:"))
  .map((line) => JSON.parse(line.slice(5)));
const report = await (await fetch(run)).json();
if (
  events.at(-1)?.payload.state !== "complete" ||
  report.investigation.state !== "complete"
)
  throw Error("Incomplete recording");
await writeFile(
  "app/fixture.json",
  JSON.stringify({ events, report }, null, 2) + "\n",
);
