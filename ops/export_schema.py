#!/usr/bin/env python3
"""Print JSON Schema for the types the web app consumes. Usage: uv run python ops/export_schema.py"""

import json

from pydantic.json_schema import models_json_schema

from origin.contracts import LedgerEvent, Report

_, schema = models_json_schema([(Report, "serialization"), (LedgerEvent, "serialization")])
print(json.dumps(schema, indent=2))
