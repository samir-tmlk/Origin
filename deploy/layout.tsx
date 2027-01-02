// Replaces web/app/layout.tsx in the image. What strangers must be told is part of every page, including
// the HTML sent before any script has run.
import "./style.css";
export const metadata = { title: "Origin · Reverse video search" };
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <aside
          aria-label="About this demo"
          style={{ padding: "10px 24px", textAlign: "center", fontSize: 14 }}
        >
          <strong>For adults only (18+).</strong> Origin searches a small
          collection of openly licensed videos, not the whole Internet. Videos
          you submit are sent to Google Gemini.
        </aside>
        {children}
      </body>
    </html>
  );
}
