import { useEffect, useRef, useState } from "react";
import { ArrowDown, ArrowUp, Plus, Shuffle, Wand2, X } from "lucide-react";

// The demo's own routes, see demo/server.py.
export type Clip = {
  source_id: string;
  start: number;
  end: number;
  crop?: boolean;
  mirror?: boolean;
  speed?: number;
  audio_source_id?: string | null;
  audio_start?: number | null;
};
export type Montage = { id: string; duration: number; clips: Clip[] };
type Source = {
  id: string;
  title: string;
  author: string | null;
  licence: string;
  page_url: string;
  duration: number;
  usable: boolean;
  available: boolean;
};
type Corpus = { sources: Source[]; index: string; explains: boolean };

export type Request = <T>(path: string, body?: FormData | object) => Promise<T>;

const treatments: Record<string, Partial<Clip>> = {
  "As it is": {},
  Cropped: { crop: true },
  Mirrored: { mirror: true },
  "Faster (1.25×)": { speed: 1.25 },
};
function treatmentOf(clip: Clip) {
  if (clip.crop) return "Cropped";
  if (clip.mirror) return "Mirrored";
  return clip.speed && clip.speed !== 1 ? "Faster (1.25×)" : "As it is";
}

export function describe(clip: Clip) {
  const edit = treatmentOf(clip);
  return [
    `${clip.source_id} ${clip.start.toFixed(1)}–${clip.end.toFixed(1)} s`,
    edit !== "As it is" && edit.toLowerCase(),
    clip.audio_source_id && "sound of " + clip.audio_source_id,
  ]
    .filter(Boolean)
    .join(" · ");
}

/** Publisher data is not trusted to be a web address. */
export function Credit({
  title,
  url,
  author,
  licence,
}: {
  title: string;
  url?: string | null;
  author?: string | null;
  licence?: string | null;
}) {
  return (
    <span className="credit">
      {url && /^https?:\/\//i.test(url) ? (
        <a href={url} target="_blank" rel="noopener noreferrer">
          {title}
        </a>
      ) : (
        <b>{title}</b>
      )}
      <small>
        {author || "Author not recorded"} · {licence || "Licence not recorded"}
      </small>
    </span>
  );
}

function Preview({ clip }: { clip: Clip }) {
  const player = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    if (player.current?.readyState) player.current.currentTime = clip.start;
  }, [clip.start]);
  return (
    <video
      key={clip.source_id}
      ref={player}
      aria-label={"Preview of " + clip.source_id}
      src={`/demo/corpus/${encodeURIComponent(clip.source_id)}/media`}
      preload="metadata"
      muted
      playsInline
      controls
      onLoadedMetadata={(e) => (e.currentTarget.currentTime = clip.start)}
    />
  );
}

function Row({
  clip,
  usable,
  place,
  count,
  change,
  move,
  remove,
}: {
  clip: Clip;
  usable: Source[];
  place: number;
  count: number;
  change: (clip: Clip) => void;
  move: (by: number) => void;
  remove: () => void;
}) {
  const named = (what: string) => `${what} of clip ${place + 1}`;
  const length = clip.end - clip.start;
  // Replacement sound starts at the same second as the picture, or earlier if that source is shorter.
  const dubbed = (id: string, start: number, seconds: number) => {
    const voice = usable.find((s) => s.id === id);
    return voice
      ? {
          audio_source_id: id,
          audio_start: Math.max(0, Math.min(start, voice.duration - seconds - 1)),
        }
      : { audio_source_id: null, audio_start: null };
  };
  function set(next: Partial<Clip>) {
    const merged = { ...clip, ...next };
    change({
      ...merged,
      ...dubbed(merged.audio_source_id ?? "", merged.start, merged.end - merged.start),
    });
  }
  return (
    <li className="pick">
      <Preview clip={clip} />
      <div>
        <label>
          Video
          <select
            aria-label={named("Video")}
            value={clip.source_id}
            onChange={(e) => {
              const duration = usable.find((s) => s.id === e.target.value)!.duration;
              const start = Math.max(0, Math.min(clip.start, duration - length - 1));
              set({ source_id: e.target.value, start, end: start + length });
            }}
          >
            {usable.map((s) => (
              <option key={s.id} value={s.id}>
                {s.title}
              </option>
            ))}
          </select>
        </label>
        <label>
          From second
          <input
            aria-label={named("Start")}
            type="number"
            min={0}
            step={0.5}
            value={clip.start}
            onChange={(e) => {
              const start = Math.max(0, Number(e.target.value));
              set({ start, end: start + length });
            }}
          />
        </label>
        <label>
          Seconds
          <input
            aria-label={named("Length")}
            type="number"
            min={3}
            max={15}
            step={0.5}
            value={Number(length.toFixed(2))}
            onChange={(e) => set({ end: clip.start + Number(e.target.value) })}
          />
        </label>
        <label>
          Edit
          <select
            aria-label={named("Edit")}
            value={treatmentOf(clip)}
            onChange={(e) =>
              set({ crop: false, mirror: false, speed: 1, ...treatments[e.target.value] })
            }
          >
            {Object.keys(treatments).map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </label>
        <label>
          Sound
          <select
            aria-label={named("Sound")}
            value={clip.audio_source_id ?? ""}
            onChange={(e) => set({ audio_source_id: e.target.value })}
          >
            <option value="">Its own</option>
            {usable
              .filter((s) => s.id !== clip.source_id)
              .map((s) => (
                <option key={s.id} value={s.id}>
                  {s.title}
                </option>
              ))}
          </select>
        </label>
      </div>
      <div className="order">
        <button
          type="button"
          aria-label={`Move clip ${place + 1} earlier`}
          disabled={place === 0}
          onClick={() => move(-1)}
        >
          <ArrowUp size={16} />
        </button>
        <button
          type="button"
          aria-label={`Move clip ${place + 1} later`}
          disabled={place === count - 1}
          onClick={() => move(1)}
        >
          <ArrowDown size={16} />
        </button>
        <button
          type="button"
          aria-label={`Remove clip ${place + 1}`}
          disabled={count === 1}
          onClick={remove}
        >
          <X size={16} />
        </button>
      </div>
    </li>
  );
}

export default function Demo({
  request,
  start,
}: {
  request: Request;
  /** Builds from these clips, or from clips drawn at random, and investigates the result. */
  start: (clips?: Clip[]) => void;
}) {
  const [corpus, setCorpus] = useState<Corpus>();
  const [clips, setClips] = useState<Clip[]>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;
    let gone = false;
    async function load() {
      try {
        const found = await request<Corpus>("/demo/corpus");
        if (gone) return;
        setCorpus(found);
        if (found.index === "preparing") timer = setTimeout(load, 3000);
      } catch {
        // A server without the demo's routes still takes uploads, so the page just leaves the demo out.
        if (!gone) setCorpus(undefined);
      }
    }
    load();
    return () => {
      gone = true;
      clearTimeout(timer);
    };
  }, []);

  async function shuffle() {
    setError("");
    try {
      setClips((await request<{ clips: Clip[] }>("/demo/recipe", {})).clips);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "No clips could be drawn");
    }
  }
  function move(from: number, by: number) {
    const next = [...clips];
    next.splice(from + by, 0, ...next.splice(from, 1));
    setClips(next);
  }

  if (!corpus) return null;
  const here = corpus.sources.filter((s) => s.available);
  const usable = here.filter((s) => s.usable);
  return (
    <section className="demo" aria-labelledby="demo">
      <h2 id="demo">No video at hand?</h2>
      <p>
        Origin cuts a montage from its openly licensed corpus, then has to work out how it was made
        from the file alone.
      </p>
      {usable.length ? (
        <button className="primary" onClick={() => start()}>
          <Wand2 size={18} />
          Build a montage and investigate it
        </button>
      ) : (
        <p role="alert">No corpus videos are downloaded on this server, so no montage can be built.</p>
      )}
      <p role="status">
        {corpus.index === "preparing"
          ? `Preparing the index of ${here.length} videos. An investigation started now waits for it.`
          : corpus.index !== "ready" && `The index ${corpus.index}.`}
        {!corpus.explains &&
          " Gemini is not configured here: edits are measured but not explained."}
      </p>

      {usable.length > 0 && (
        <details
          onToggle={(e) => {
            if (e.currentTarget.open && !clips.length) shuffle();
          }}
        >
          <summary>Pick the clips and their order</summary>
          {error && <p role="alert">{error}</p>}
          <ol>
            {clips.map((clip, i) => (
              <Row
                key={i}
                clip={clip}
                usable={usable}
                place={i}
                count={clips.length}
                change={(next) => setClips(clips.map((c, j) => (j === i ? next : c)))}
                move={(by) => move(i, by)}
                remove={() => setClips(clips.filter((_, j) => j !== i))}
              />
            ))}
          </ol>
          <div className="actions">
            <button
              type="button"
              disabled={clips.length >= 8}
              onClick={() =>
                setClips([...clips, { source_id: usable[0].id, start: 20, end: 25 }])
              }
            >
              <Plus size={16} />
              Add a clip
            </button>
            <button type="button" onClick={shuffle}>
              <Shuffle size={16} />
              Draw other clips
            </button>
            <button className="primary" disabled={!clips.length} onClick={() => start(clips)}>
              Build this montage and investigate it
            </button>
          </div>
        </details>
      )}
      <details>
        <summary>
          The corpus: {here.length} videos that are searched, with their licences
        </summary>
        <ul>
          {here.map((s) => (
            <li key={s.id}>
              <Credit title={s.title} url={s.page_url} author={s.author} licence={s.licence} />
            </li>
          ))}
        </ul>
      </details>
    </section>
  );
}
