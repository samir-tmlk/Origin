# T14 Gemini in the pipeline
Needs: T05, T07

After decompiling, have Gemini transcribe the submitted clip and the removed or surrounding source passage,
explain what each removal, reorder or audio change does to the meaning, check subtitles against speech,
and let the Skeptic challenge each explanation. This is what judges see Gemini do, so it must work live.

Accept: with labelled recorded responses, a removed passage yields an interpretation finding that cites the
measured edit; a live test, skipped without a key, does the same on generated speech media; without a key or
on failure the report is still produced and says the edit was not interpreted.

The build uses a free-tier key: keep live tests to a few calls, on the models named in `.env.example`,
and make them skip, not fail, on HTTP 429 or 503.
