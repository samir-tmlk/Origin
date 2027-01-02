import { execFileSync } from "node:child_process";
import { writeFile } from "node:fs/promises";
import { compile } from "json-schema-to-typescript";

const schema = JSON.parse(
  execFileSync(process.env.PYTHON || "../.venv/bin/python", [
    "../ops/export_schema.py",
  ]),
);
const output = await compile(
  {
    ...schema,
    type: "object",
    additionalProperties: false,
    properties: {
      report: { $ref: "#/$defs/Report" },
      event: { $ref: "#/$defs/LedgerEvent" },
    },
  },
  "Contracts",
  { declareExternallyReferenced: true, ignoreMinAndMaxItems: true },
);
await writeFile("app/contracts.ts", output);
