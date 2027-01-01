# T08 Discovery connectors
Wave 2 · Needs: T00

Implement `ports.Connector` for: local corpus, user-suggested URL, Wikimedia Commons, Internet Archive, YouTube Data API (search only).
Optional after that: a web search API, frame reverse search (check its terms first).

- Read `docs/constraints.md`. No Gemini grounding for discovery. No YouTube downloads.
- Enforce each policy and quota in a shared base class; cache within the terms.
- URL fetching blocks private and link-local addresses, including after redirects.
- Record each licence on the `Source`.

Accept: tests run offline on recorded responses; `fetch` returns None where not permitted; exceeding quota raises before any request; SSRF cases refused.
