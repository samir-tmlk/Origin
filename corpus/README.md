# Corpus

`manifest.json` lists openly licensed videos from Wikimedia Commons and the Internet Archive. Media is never
committed. `python corpus/fetch.py` downloads it into `$ORIGIN_DATA_DIR/corpus` and checks every SHA-256.

Wikimedia throttles bulk downloads: after roughly 200 MB it has asked for a 10 minute pause. The script waits
as long as it is told, so a first download can take about half an hour. Run it again if it gives up; finished
files are kept.

It connects directly, without a proxy, and only to public addresses, also after redirects. The one exception is a
manifest URL that spells out a loopback address and port, which the offline tests use. Names that resolve to
loopback, and redirects to it from elsewhere, are refused.

| Field | Meaning |
|---|---|
| `split` | `tune`, `gate` or `final`. No video is in two splits |
| `licence`, `licence_url`, `author` | As stated on `page_url`. Nobody has checked these claims independently |
| `spoken` | Speech that carries meaning. `false` also covers films whose sound nobody has checked |
| `lookalike_group` | Different recordings that are easy to confuse: same speaker, room, event or series |

The splits share some speakers and series (the weekly addresses, for instance), but no recording.
`final` has speeches, statements and interviews but no hearing. C-SPAN's own coverage of committee hearings is
left out even where Commons calls it public domain, because that claim is doubtful.

When adding a video, check that it shares no footage with the others in its split. Otherwise the generated
ground truth is ambiguous and a correct answer can be scored as wrong. Title and end cards that a series
shares are fine: seeded montages never cut from the first or last 10 seconds (15% of a short video).
