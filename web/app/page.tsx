"use client";
import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  Layers,
  Link2,
  Upload,
  ArrowRight,
  X,
  FlaskConical,
  FileVideo,
} from "lucide-react";
import type { LedgerEvent, Report, Investigation } from "./contracts";
import recording from "./fixture.json";
import Results from "./results";
import Demo, { describe, type Clip, type Montage } from "./demo";

const offline = process.env.NEXT_PUBLIC_CONNECTED !== "yes";

function Film() {
  return (
    <svg className="film" viewBox="0 0 360 128" aria-hidden="true">
      <defs>
        <pattern id="holes" width="12" height="8" patternUnits="userSpaceOnUse">
          <rect x="3" width="6" height="5" rx="1" fill="#faf9f6" />
        </pattern>
        <clipPath id="strip">
          <rect x="15" y="21" width="330" height="86" rx="2" />
        </clipPath>
      </defs>
      <g transform="rotate(-5 180 64)">
        <rect x="12" y="8" width="336" height="112" rx="5" fill="#241c40" />
        <path fill="url(#holes)" d="M14 15h332v7H14zM14 111h332v7H14z" />
        <g clipPath="url(#strip)">
          <rect width="360" height="110" fill="#c6bcff" />
          <circle cx="199" cy="48" r="20" fill="#fff3ba" />
          <path
            fill="#8974df"
            d="M0 68L45 31L95 72L158 36L212 72L282 32L360 80V115H0"
          />
          <path
            fill="#593db2"
            d="M0 80L64 57L115 86L181 59L234 84L319 46L360 77V115H0"
          />
          <path fill="#322369" d="M0 68Q60 102 121 88T231 90T360 68V115H0" />
          <path stroke="#241c40" strokeWidth="5" d="M117 20V110M243 20V110" />
        </g>
      </g>
    </svg>
  );
}

function stateOf(event: LedgerEvent) {
  const initial = event.payload.investigation as Investigation | undefined;
  return String(event.payload.state ?? initial?.state ?? "");
}
function Ledger({ events }: { events: LedgerEvent[] }) {
  return (
    <ol aria-live="polite">
      {events.map((e) => (
        <li key={e.seq}>
          <time>{e.at.slice(11, 19)} UTC</time> <b>{e.kind}</b>{" "}
          {e.kind === "failure"
            ? [e.payload.component, e.payload.message].join(" · ")
            : [stateOf(e), e.payload.note].filter(Boolean).join(" · ") ||
              String(e.payload.id ?? "")}
        </li>
      ))}
    </ol>
  );
}

export default function Home() {
  const [file, setFile] = useState<File>();
  const input = useRef<HTMLInputElement>(null);
  const [active, setActive] = useState(false);
  const [fixture, setFixture] = useState(offline);
  const [events, setEvents] = useState<LedgerEvent[]>([]);
  const [report, setReport] = useState<Report>();
  const [error, setError] = useState("");
  const [step, setStep] = useState("");
  const [montage, setMontage] = useState<Montage>();
  const [leftOut, setLeftOut] = useState<string[]>([]);
  const stream = useRef<EventSource | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => () => stream.current?.close(), []);
  useEffect(() => {
    heading.current?.focus();
  }, [active, report]);

  async function request<T>(path: string, body?: FormData | object): Promise<T> {
    const response = await fetch(
      path,
      !body
        ? { cache: "no-store" }
        : body instanceof FormData
          ? { method: "POST", body }
          : {
              method: "POST",
              body: JSON.stringify(body),
              headers: { "Content-Type": "application/json" },
            },
    );
    if (response.headers.get("X-Origin-Fixture") === "true") setFixture(true);
    if (!response.ok) {
      const info = await response.json().catch(() => null);
      throw Error(
        typeof info?.detail === "string"
          ? info.detail
          : "The request failed (" + response.status + ")",
      );
    }
    return response.json();
  }
  function fail(reason: unknown) {
    stream.current?.close();
    setStep("");
    setError(
      reason instanceof Error ? reason.message : "Unable to read investigation",
    );
  }
  function follow(run: Investigation) {
    const path = "/investigations/" + encodeURIComponent(run.id);
    const source = new EventSource(path + "/events");
    stream.current = source;
    source.onopen = () => setError("");
    source.onerror = () =>
      setError(
        source.readyState === EventSource.CLOSED
          ? "Ledger unavailable"
          : "Ledger disconnected. Reconnecting…",
      );
    source.onmessage = async (message) => {
      try {
        const event: LedgerEvent = JSON.parse(message.data);
        if (event.investigation_id !== run.id)
          throw Error("Unexpected investigation ID");
        if (event.payload.fixture === true) setFixture(true);
        setEvents((previous) => [...previous, event]);
        if (
          event.kind === "stage" &&
          ["complete", "partial", "failed"].includes(stateOf(event))
        ) {
          source.close();
          setReport(await request<Report>(path));
        }
      } catch (reason) {
        fail(reason);
      }
    };
  }
  /** Clear the last run, so that nothing of it is taken for the new one. */
  async function begin(submit: () => Promise<Investigation>) {
    stream.current?.close();
    setActive(true);
    setFixture(offline);
    setEvents([]);
    setReport(undefined);
    setError("");
    try {
      const run = await submit();
      setStep("");
      follow(run);
    } catch (reason) {
      fail(reason);
    }
  }
  function investigate(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    if (offline) {
      setActive(true);
      setEvents(recording.events as LedgerEvent[]);
      return;
    }
    if (file) form.set("file", file);
    begin(() => {
      setStep("Sending the video…");
      return request("/investigations", form);
    });
  }
  function search(built: Montage, without: string[]) {
    setStep("Submitting the montage file…");
    setLeftOut(without);
    return request<Investigation>(
      "/demo/montages/" + built.id + "/investigations",
      { without },
    );
  }
  function demonstrate(clips?: Clip[]) {
    setMontage(undefined);
    begin(async () => {
      setStep("Building the montage…");
      const recipe = clips
        ? { clips }
        : await request<{ clips: Clip[] }>("/demo/recipe", {});
      const built = await request<Montage>("/demo/montages", recipe);
      setMontage(built);
      return search(built, []);
    });
  }

  return (
    <>
      <header>
        <a href="/" className="logo">
          <Layers size={26} strokeWidth={2.6} />
          Origin
        </a>
        {active && <a href="/">New investigation</a>}
      </header>
      {fixture && (
        <div className="banner">
          <FlaskConical size={16} />{" "}
          <span>
            <strong>Fixture data</strong> ·{" "}
            {offline
              ? "Recorded example with synthetic previews. Your input stays on this device."
              : "The API is replaying an example. Your input was not analysed."}
          </span>
        </div>
      )}
      {!active ? (
        <main className="home">
          <Film />
          <h1>Find the original.</h1>
          <p>Trace a video back to its sources and see how it was edited.</p>
          <form onSubmit={investigate}>
            {file ? (
              <>
                <FileVideo />
                <span className="filename">{file.name}</span>
                <button
                  aria-label="Remove file"
                  type="button"
                  onClick={() => {
                    setFile(undefined);
                    if (input.current) input.current.value = "";
                  }}
                >
                  <X />
                </button>
              </>
            ) : (
              <>
                <Link2 />
                <input
                  aria-label="Video URL"
                  type="url"
                  pattern="https?://.+"
                  required={!offline}
                  name="url"
                  placeholder="Paste a video URL"
                />
                <button type="button" onClick={() => input.current?.click()}>
                  <Upload size={17} />
                  Upload file
                </button>
              </>
            )}
            <input
              hidden
              type="file"
              accept="video/*"
              ref={input}
              onChange={(e) => setFile(e.target.files?.[0])}
            />
            <button className="primary">
              Investigate <ArrowRight size={18} />
            </button>
          </form>
          {!offline && <Demo request={request} start={demonstrate} />}
        </main>
      ) : (
        <main>
          <h1 tabIndex={-1} ref={heading}>
            {report ? "Decompiled video" : "Investigation ledger"}
          </h1>
          {step && <p role="status">{step}</p>}
          {error && <p role="alert">{error}</p>}
          {montage && (
            <details>
              <summary>What was built, which Origin was not told</summary>
              <ol>
                {montage.clips.map((clip, i) => (
                  <li key={i}>{describe(clip)}</li>
                ))}
              </ol>
            </details>
          )}
          {montage && report && leftOut.length > 0 && (
            <p>
              Searched without {leftOut.join(", ")}.{" "}
              <button onClick={() => begin(() => search(montage, []))}>
                Search the whole corpus again
              </button>
            </p>
          )}
          {report ? (
            <>
              <Results
                report={report}
                offline={offline}
                fixture={fixture}
                without={
                  montage &&
                  ((id) =>
                    begin(() => search(montage, [...leftOut, id])))
                }
              />
              <details>
                <summary>Investigation ledger</summary>
                <Ledger events={events} />
              </details>
            </>
          ) : (
            <>
              <Ledger events={events} />
              {offline && (
                <button
                  className="primary"
                  onClick={() => setReport(recording.report as Report)}
                >
                  View timeline <ArrowRight size={18} />
                </button>
              )}
            </>
          )}
        </main>
      )}
    </>
  );
}
