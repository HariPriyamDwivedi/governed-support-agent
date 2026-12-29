/** Pieces both the customer and the manager see. */
import { Download, FileText, Play, X } from "lucide-react";
import { Fragment, type ReactNode, useEffect, useRef, useState } from "react";
import type { FileInfo, Order, Session } from "./api";
import { date, fileName, hiddenLabel, money, paidBy, sentence, total } from "./text";

/** A shop bill for one order. */
export function Bill({ order, children }: { order: Order; children?: ReactNode }) {
  return (
    <div className="bill">
      <div className="bill-top">
        <strong>{order.order_id}</strong>
        <span className={`stamp ${order.status}`}>{sentence(order.status)}</span>
      </div>
      <p className="bill-note">
        {date(order.placed_on)}, {sentence(order.shipping_method).toLowerCase()} delivery
      </p>
      <ul>
        {order.items.map((item) => (
          <li key={item.name}>
            <span>{item.name}</span>
            <span className="amount">{money(item.price)}</span>
          </li>
        ))}
      </ul>
      <div className="bill-total">
        <span>{paidBy(order.payment_method)}</span>
        <span className="amount">{money(total(order))}</span>
      </div>
      {children}
    </div>
  );
}

function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|<[A-Z_]+_\d+>)/).map((part, i) => {
    const hidden = part.match(/^<([A-Z_]+)_\d+>$/);
    if (hidden) return <span key={i} className="hidden-value">{hiddenLabel(hidden[1]!)}</span>;
    if (part.startsWith("**") && part.length > 4) return <strong key={i}>{part.slice(2, -2)}</strong>;
    return <Fragment key={i}>{part}</Fragment>;
  });
}

/** A reply as paragraphs and lists. Details the manager can't see become labels. */
export function Prose({ text }: { text: string }) {
  const blocks: { list: boolean; lines: string[] }[] = [];
  for (const line of text.split("\n")) {
    const item = line.match(/^\s*(?:[*•-]|\d+\.)\s+(.*)/);
    const last = blocks.at(-1);
    if (item) last?.list ? last.lines.push(item[1]!) : blocks.push({ list: true, lines: [item[1]!] });
    else if (line.trim()) blocks.push({ list: false, lines: [line] });
  }
  return (
    <div className="prose">
      {blocks.map((b, i) =>
        b.list ? <ul key={i}>{b.lines.map((l, j) => <li key={j}>{inline(l)}</li>)}</ul> : <p key={i}>{inline(b.lines[0]!)}</p>,
      )}
    </div>
  );
}

/** Files are private, so they are fetched with the person's token. */
function useFile(session: Session, file: FileInfo) {
  const [url, setUrl] = useState("");
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const stop = new AbortController();
    let made = "";
    session.file(file.file_id, stop.signal).then(
      (blob) => {
        if (!stop.signal.aborted) setUrl((made = URL.createObjectURL(blob)));
      },
      () => !stop.signal.aborted && setFailed(true),
    );
    return () => {
      stop.abort();
      if (made) URL.revokeObjectURL(made);
    };
  }, [session, file.file_id]);
  return { url, failed };
}

function SentFile({ session, file }: { session: Session; file: FileInfo }) {
  const { url, failed } = useFile(session, file);
  const dialog = useRef<HTMLDialogElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const name = fileName(file);
  if (failed) return <span className="file-tile">{name} no longer available</span>;
  if (file.kind === "document") {
    return (
      <a className="file-tile" href={url || undefined} download="document.pdf">
        <FileText size={20} aria-hidden /> PDF <Download size={16} aria-label="Download" />
      </a>
    );
  }
  return (
    <>
      <button className="file-thumb" disabled={!url} onClick={() => dialog.current?.showModal()} aria-label={`Open ${name.toLowerCase()}`}>
        {url && (file.kind === "photo" ? <img src={url} alt="" /> : <video src={url} muted preload="metadata" />)}
        {file.kind === "video" && <Play className="play" size={28} fill="currentColor" aria-hidden />}
      </button>
      <dialog ref={dialog} className="viewer" onClose={() => video.current?.pause()} onClick={(e) => e.target === dialog.current && dialog.current.close()}>
        <button className="viewer-close" onClick={() => dialog.current?.close()} aria-label="Close">
          <X size={22} />
        </button>
        {url && (file.kind === "photo" ? <img src={url} alt="Photo sent by the customer" /> : <video ref={video} src={url} controls />)}
      </dialog>
    </>
  );
}

export function SentFiles({ session, files }: { session: Session; files: FileInfo[] }) {
  if (!files.length) return null;
  return <div className="files">{files.map((f) => <SentFile key={f.file_id} session={session} file={f} />)}</div>;
}

/** Runs now and then every few seconds while the page is on screen. */
export function usePolling(run: () => Promise<unknown>, seconds: number, on = true) {
  const latest = useRef(run);
  latest.current = run;
  useEffect(() => {
    if (!on) return;
    const tick = () => void (document.visibilityState === "visible" && latest.current().catch(() => {}));
    tick();
    const timer = setInterval(tick, seconds * 1000);
    document.addEventListener("visibilitychange", tick);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", tick);
    };
  }, [seconds, on]);
}
