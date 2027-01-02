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
            : stateOf(e) || String(e.payload.id ?? "")}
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
  const stream = useRef<EventSource | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => () => stream.current?.close(), []);
  useEffect(() => {
    heading.current?.focus();
  }, [active, report]);

  async function request(path: string, body?: FormData) {
    const response = await fetch(
      path,
      body ? { method: "POST", body } : { cache: "no-store" },
    );
    if (response.headers.get("X-Origin-Fixture") === "true") setFixture(true);
    if (!response.ok) {
      const info = await response.json().catch(() => null);
      throw Error(
        info?.detail ||
          "Investigation request failed (" + response.status + ")",
      );
    }
    return response.json();
  }
  function fail(reason: unknown) {
    stream.current?.close();
    setError(
      reason instanceof Error ? reason.message : "Unable to read investigation",
    );
  }
  async function investigate(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    setActive(true);
    if (offline) {
      setEvents(recording.events as LedgerEvent[]);
      return;
    }
    if (file) form.set("file", file);
    try {
      const run: Investigation = await request("/investigations", form);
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
            setReport(await request(path));
          }
        } catch (reason) {
          fail(reason);
        }
      };
    } catch (reason) {
      fail(reason);
    }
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
        </main>
      ) : (
        <main>
          <h1 tabIndex={-1} ref={heading}>
            {report ? "Decompiled video" : "Investigation ledger"}
          </h1>
          {error && <p role="alert">{error}</p>}
          {report ? (
            <>
              <Results report={report} offline={offline} fixture={fixture} />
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
