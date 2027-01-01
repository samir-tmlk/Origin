# External constraints

Checked 2027-01-01. These move quickly: re-check before relying on one. This is an engineering reading, not legal advice.

| Constraint | Design consequence | Source |
|---|---|---|
| Grounding with Google Search: collecting its links programmatically, indexing them or using them to pick pages to scrape is a violation | **Never use grounding for source discovery.** At most, show grounded answers with their Search Suggestions to the user who asked | [Gemini API terms](https://ai.google.dev/gemini-api/terms) |
| Custom Search JSON API ends 2027-01-01 | Do not build on it | [secondary report](https://www.tinyfish.ai/blog/google-custom-search-api-shutdown) |
| Brave Search API: no storing results beyond transient use without a custom plan (secondary reading) | Web search results are transient leads | [Brave terms](https://api-dashboard.search.brave.com/terms-of-service) |
| YouTube API: downloading content is not permitted | YouTube matches can only be `observed` or `reported` | [developer policies](https://developers.google.com/youtube/terms/developer-policies) |
| YouTube `search.list`: default 100 calls per day | Ration, rank leads before searching, respect cache rules | [quota costs](https://developers.google.com/youtube/v3/determine_quota_cost) |
| Gemini accepts public YouTube URLs (preview; free tier 8 h of video per day) | Enables the `observed` tier; must degrade cleanly if withdrawn | [video understanding](https://ai.google.dev/gemini-api/docs/video-understanding) |
| Default video sampling is 1 frame per second (configurable up to 24) | Model timestamps are approximate | same |
| `gemini-embedding-2` takes short video inputs (about 80 s with audio) | Semantic retrieval per shot, not per file; never a substitute for copy detection | [model page](https://ai.google.dev/gemini-api/docs/models/gemini-embedding-2) |
| Serving users in the EEA, Switzerland or the UK requires Paid Services; API clients must not be directed at under-18s | The public demo needs a paid Gemini key and an 18+ notice | [Gemini API terms](https://ai.google.dev/gemini-api/terms) |
| Model IDs change often; `gemini-4-argon` and 2.5 models are already deprecated | Model IDs live in configuration only | [models](https://ai.google.dev/gemini-api/docs/models) |
| SSCD: code is MIT, weights carry no stated licence, repo archived | Baseline is PDQ-style frame hashing; SSCD is an optional, measured upgrade | [repo](https://github.com/facebookresearch/sscd-copy-detection) |

## Not yet verified

- Storage and display terms for Cloud Vision Web Detection (frame reverse search).
- Rate limits and per-item licences for Internet Archive and Wikimedia Commons.
- Whether the EVID-Bench data is downloadable and under what licence.
- Which Gemini models and quotas the team's own API key can use.
- Hackathon submission rules: see [hackathon](hackathon.md).
