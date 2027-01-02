import { useEffect, useRef, useState } from "react";
import { Pause, Play, X, BookOpen } from "lucide-react";
import type { Report, Interval, Timeline, Block } from "./contracts";
import { Credit } from "./demo";

function clock(t: number) {
  const ms = Math.round(t * 1000);
  return (
    String(Math.floor(ms / 60000)).padStart(2, "0") +
    ":" +
    String(Math.floor(ms / 1000) % 60).padStart(2, "0") +
    (ms % 1000 ? "." + String(ms % 1000).padStart(3, "0") : "")
  );
}
const span = (i: Interval) => clock(i.start) + "–" + clock(i.end);
const lengthOf = (i: Interval) => i.end - i.start;

function mappedTime(block: Block, time: number) {
  if (!block.reference || !block.source_id) return;
  const rate = lengthOf(block.reference) / lengthOf(block.query);
  return {
    rate,
    time: block.reference.start + (time - block.query.start) * rate,
  };
}

function Compare({
  timeline,
  report,
  offline,
  inspect,
}: {
  timeline: Timeline;
  report: Report;
  offline: boolean;
  inspect: (label: string, ids: string[]) => void;
}) {
  const { blocks, duration } = timeline;
  const submission = useRef<HTMLVideoElement>(null);
  const source = useRef<HTMLVideoElement>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState("");
  const [sourceError, setSourceError] = useState("");
  const current =
    blocks.find((b) => time < b.query.end) ?? blocks[blocks.length - 1];
  const match = mappedTime(current, time);
  const original = report.sources?.find((s) => s.id === current.source_id);
  const sources = Array.from(
    new Set(blocks.flatMap((b) => (b.source_id ? [b.source_id] : []))),
  );
  const media = (id: string) =>
    offline
      ? "/" + encodeURIComponent(id) + ".mp4"
      : "/investigations/" +
        encodeURIComponent(report.investigation.id) +
        "/media/" +
        encodeURIComponent(id);
  const ids = (b: Block) =>
    report.correspondences
      ?.filter((c) => b.correspondence_ids?.includes(c.id))
      .flatMap((c) => c.evidence_ids) ?? [];
  const label = (b: Block) =>
    span(b.query) +
    " · " +
    (b.source_id && b.reference
      ? b.source_id + " " + span(b.reference)
      : "Unattributed");

  useEffect(() => {
    if (!playing) return;
    let frame: number;
    function tick() {
      if (submission.current) setTime(submission.current.currentTime);
      frame = requestAnimationFrame(tick);
    }
    tick();
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  useEffect(() => {
    const player = source.current;
    const mapped = mappedTime(current, time);
    if (!player || !mapped || player.readyState === 0 || sourceError) return;
    try {
      player.playbackRate = mapped.rate;
      if (Math.abs(player.currentTime - mapped.time) > (playing ? 0.12 : 0.001))
        player.currentTime = mapped.time;
      if (playing && player.paused)
        player.play().catch((err) => {
          if (err.name !== "AbortError")
            setSourceError("Source playback failed");
        });
      if (!playing) player.pause();
    } catch {
      setSourceError("Cannot synchronize this playback rate");
    }
  }, [current, time, playing, sourceError]);

  function seek(t: number) {
    if (submission.current) submission.current.currentTime = t;
    setTime(t);
  }
  const columns = {
    gridTemplateColumns: blocks.map((b) => lengthOf(b.query) + "fr").join(" "),
  };
  return (
    <>
      <h2>Compare</h2>
      <div className="players">
        <section>
          <h3>
            Submission <time>{clock(time)}</time>
          </h3>
          <video
            aria-label="Submission"
            playsInline
            ref={submission}
            src={media(timeline.submission_asset_id)}
            onPlay={() => setPlaying(true)}
            onPause={(e) => {
              setPlaying(false);
              setTime(e.currentTarget.currentTime);
            }}
            onError={() => setError("Submission media unavailable")}
          />
          {error && <p role="alert">{error}</p>}
        </section>
        <section>
          <h3>
            {original?.title || current.source_id || "Unattributed"}{" "}
            <time>{match && clock(match.time)}</time>
          </h3>
          {match && original?.asset_id ? (
            <video
              key={original.asset_id}
              aria-label="Source"
              playsInline
              muted
              ref={source}
              src={media(original.asset_id)}
              onLoadedMetadata={(e) => {
                setSourceError("");
                e.currentTarget.currentTime = match.time;
              }}
              onError={() => setSourceError("Source media unavailable")}
            />
          ) : (
            <div className="empty">
              {match ? "Source media unavailable" : "Unattributed"}
            </div>
          )}
          {match && sourceError && <p role="alert">{sourceError}</p>}
          {original && (
            <small>
              {original.publisher || "Author not recorded"} ·{" "}
              {original.licence || "Licence not recorded"}
            </small>
          )}
        </section>
      </div>
      <div className="transport">
        <button
          aria-label={playing ? "Pause" : "Play"}
          disabled={!!error}
          onClick={() => {
            const player = submission.current;
            if (player?.paused)
              player.play().catch(() => setError("Submission playback failed"));
            else player?.pause();
          }}
        >
          {playing ? <Pause /> : <Play />}
        </button>
        <input
          aria-label="Seek submission"
          type="range"
          min={0}
          max={duration}
          step={0.01}
          value={time}
          onChange={(e) => seek(Number(e.target.value))}
        />
        <time>{clock(duration)}</time>
        <button onClick={() => inspect(label(current), ids(current))}>
          <BookOpen size={16} />
          Evidence
        </button>
      </div>
      <h2>Timeline</h2>
      <div className="tracks">
        <div className="track">
          <b>Submission</b>
          <div style={columns}>
            {blocks.map((b, i) => (
              <button
                key={i}
                className={b.source_id ? "clip" : "gap"}
                aria-current={current === b}
                title={label(b)}
                onClick={() => seek(b.query.start)}
              >
                {span(b.query)} · {b.source_id ?? "Unattributed"}
              </button>
            ))}
          </div>
        </div>
        {sources.map((id) => (
          <div className="track" key={id}>
            <b>{id}</b>
            <div style={columns}>
              {blocks.map((b, i) =>
                b.source_id === id && b.reference ? (
                  <button
                    key={i}
                    title={label(b)}
                    onClick={() => seek(b.query.start)}
                  >
                    {span(b.reference)}
                  </button>
                ) : (
                  <span key={i} />
                ),
              )}
            </div>
          </div>
        ))}
      </div>
    </>
  );
}

export default function Results({
  report,
  offline,
  fixture,
  without,
}: {
  report: Report;
  offline: boolean;
  fixture: boolean;
  /** Search again with this source taken out of the corpus. Only the demo can. */
  without?: (sourceId: string) => void;
}) {
  const drawer = useRef<HTMLDialogElement>(null);
  const [claim, setClaim] = useState({ label: "", ids: [] as string[] });
  function inspect(label: string, ids: string[]) {
    setClaim({ label, ids: [...new Set(ids)] });
    drawer.current?.showModal();
  }
  const scope = report.searched_scope?.join(", ") || "No scope recorded";
  const used = new Set(
    report.timeline?.blocks.flatMap((b) => [b.source_id, b.audio_source_id]),
  );
  const found = report.sources?.filter((s) => used.has(s.id)) ?? [];
  const others = report.sources?.filter((s) => !used.has(s.id)) ?? [];
  const readings = report.findings?.filter((f) => f.interpretation) ?? [];
  const models = new Set(
    report.evidence
      ?.map((e) => e.producer)
      .filter((name) => name.startsWith("gemini")),
  );
  const credit = (s: (typeof found)[number]) => (
    <Credit
      title={s.title || s.id}
      url={s.url}
      author={s.publisher}
      licence={s.licence}
    />
  );
  function row(label: string, ids: string[], key: string) {
    return (
      <button key={key} className="claim" onClick={() => inspect(label, ids)}>
        <span>{label}</span>
        <strong>Evidence ↗</strong>
      </button>
    );
  }
  return (
    <>
      <p>
        {report.investigation.state} · Searched scope — {scope}
      </p>
      {report.timeline ? (
        <Compare
          timeline={report.timeline}
          report={report}
          offline={offline}
          inspect={inspect}
        />
      ) : (
        <p>No timeline recorded</p>
      )}
      {readings.length > 0 && (
        <>
          <h2>What the edits change</h2>
          <p>
            Interpretation by {[...models].join(", ") || "a model"}, not a
            measurement.
          </p>
          {readings.map((f) =>
            row(
              f.status.replaceAll("_", " ") + " · " + f.statement,
              f.evidence_ids,
              "reading" + f.id,
            ),
          )}
        </>
      )}
      {found.length > 0 && (
        <>
          <h2>Sources found</h2>
          <ul>
            {found.map((s) => (
              <li key={s.id} className="source">
                {credit(s)}
                {without && (
                  <button onClick={() => without(s.id)}>
                    Search again without it
                  </button>
                )}
              </li>
            ))}
          </ul>
        </>
      )}
      <h2>Edits and findings</h2>
      {report.timeline?.edits?.map((e, i) =>
        row(
          [
            e.kind.replaceAll("_", " "),
            e.query && "Submission " + span(e.query),
            e.source_id,
            e.reference && "Source " + span(e.reference),
          ]
            .filter(Boolean)
            .join(" · "),
          e.evidence_ids,
          "edit" + i,
        ),
      )}
      {report.findings
        ?.filter((f) => !f.interpretation)
        .map((f) =>
          row(
            f.status.replaceAll("_", " ") + " · " + f.statement,
            f.evidence_ids,
            "finding" + f.id,
          ),
        )}
      {report.edges?.map((edge, i) =>
        row(
          [
            edge.from_source_id,
            edge.relation.replaceAll("_", " "),
            edge.to_source_id,
          ].join(" · "),
          [...edge.evidence_ids, ...(edge.direction_evidence_ids ?? [])],
          "edge" + i,
        ),
      )}
      {report.unresolved?.map((item, i) =>
        row("Unresolved · " + item, [], "unresolved" + i),
      )}
      {!offline && report.timeline && (
        <p>
          <a
            href={
              "/investigations/" +
              encodeURIComponent(report.investigation.id) +
              "/export.otio"
            }
          >
            Export the timeline for a video editor (OpenTimelineIO)
          </a>
        </p>
      )}
      {others.length > 0 && (
        <details>
          <summary>Searched without a match in the timeline: {others.length}</summary>
          <ul>
            {others.map((s) => (
              <li key={s.id}>{credit(s)}</li>
            ))}
          </ul>
        </details>
      )}
      <dialog ref={drawer} aria-labelledby="evidence">
        <button
          className="close"
          aria-label="Close evidence"
          onClick={() => drawer.current?.close()}
        >
          <X />
        </button>
        <h2 id="evidence">Evidence</h2>
        {fixture && <strong>Fixture data</strong>}
        <p>{claim.label}</p>
        <h3>Searched scope</h3>
        <p>{scope}</p>
        {!claim.ids.length && <p>No evidence cited</p>}
        {claim.ids.map((id) => {
          const item = report.evidence?.find((e) => e.id === id);
          return item ? (
            <article key={id}>
              <h3>Tier · {item.tier}</h3>
              <p>{item.summary}</p>
              <small>
                {item.id} · {item.producer}
              </small>
              {report.correspondences
                ?.filter((c) => c.evidence_ids.includes(id))
                .map((c) => (
                  <p key={c.id}>
                    {c.modality} · {span(c.query)} → {c.source_id}{" "}
                    {span(c.reference)}
                  </p>
                ))}
            </article>
          ) : (
            <p key={id}>Missing evidence {id}</p>
          );
        })}
      </dialog>
    </>
  );
}
