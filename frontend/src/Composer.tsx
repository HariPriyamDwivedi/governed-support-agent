import { FileText, Film, Image, Paperclip, SendHorizontal, X } from "lucide-react";
import { type DragEvent, type FormEvent, type Ref, useImperativeHandle, useRef, useState } from "react";
import type { FileInfo, Session } from "./api";
import { fileName } from "./text";

const ACCEPT = "image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/webm,application/pdf";
const MOST = 4;
const ICONS = { photo: Image, video: Film, document: FileText };

type Pending = { key: string; name: string; sent: FileInfo | null; error: string };
export type ComposerHandle = { fill: (text: string) => void; pickFiles: () => void };

type Props = {
  session: Session;
  busy: boolean;
  ref: Ref<ComposerHandle>;
  /** Resolves to true once the message has been taken. */
  onSend: (text: string, files: FileInfo[]) => Promise<boolean>;
};

export function Composer({ session, busy, ref, onSend }: Props) {
  const [text, setText] = useState("");
  const [files, setFiles] = useState<Pending[]>([]);
  const [dragging, setDragging] = useState(false);
  const [note, setNote] = useState("");
  const box = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);

  useImperativeHandle(ref, () => ({
    fill: (value) => {
      setText(value);
      box.current?.focus();
    },
    pickFiles: () => picker.current?.click(),
  }));

  function add(chosen: File[]) {
    const room = MOST - files.length;
    setNote(chosen.length > room ? `You can send ${MOST} files in one message.` : "");
    for (const file of chosen.slice(0, room)) {
      const key = crypto.randomUUID();
      setFiles((all) => [...all, { key, name: file.name, sent: null, error: "" }]);
      const update = (change: Partial<Pending>) => setFiles((all) => all.map((f) => (f.key === key ? { ...f, ...change } : f)));
      session.upload(file).then(
        (sent) => update({ sent }),
        (error: Error) => update({ error: error.message }),
      );
    }
  }

  const ready = files.flatMap((f) => (f.sent ? [f.sent] : []));
  const uploading = files.some((f) => !f.sent && !f.error);
  const canSend = !busy && !uploading && (text.trim() !== "" || ready.length > 0);

  async function submit(e?: FormEvent) {
    e?.preventDefault();
    if (!canSend) return;
    const message = text.trim() || `I'm sending ${ready.length === 1 ? `a ${fileName(ready[0]!) === "PDF" ? "PDF" : ready[0]!.kind}` : "some files"} about my problem.`;
    const before = { text, files };
    setText("");
    setFiles([]);
    setNote("");
    if (!(await onSend(message, ready))) {
      setText(before.text);
      setFiles(before.files);
    }
  }
  function drop(e: DragEvent) {
    e.preventDefault();
    setDragging(false);
    add([...e.dataTransfer.files]);
  }

  return (
    <form
      className={`composer ${dragging ? "dragging" : ""}`}
      onSubmit={submit}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={drop}
    >
      {files.length > 0 && (
        <ul className="tray">
          {files.map((f) => {
            const Icon = ICONS[f.sent?.kind ?? "document"];
            return (
              <li key={f.key} className={f.error ? "bad" : ""}>
                <Icon size={18} aria-hidden />
                <span className="tray-name">
                  {f.name}
                  <small>{f.error || (f.sent ? "Ready to send" : "Uploading…")}</small>
                </span>
                <button type="button" onClick={() => setFiles((all) => all.filter((x) => x.key !== f.key))} aria-label={`Remove ${f.name}`}>
                  <X size={16} />
                </button>
              </li>
            );
          })}
        </ul>
      )}
      {note && <p className="composer-note" role="status">{note}</p>}
      <div className="composer-row">
        <button type="button" className="icon-button" onClick={() => picker.current?.click()} disabled={files.length >= MOST} aria-label="Add a photo, video or PDF" title="Add a photo, video or PDF">
          <Paperclip size={21} />
        </button>
        <input
          ref={picker}
          type="file"
          accept={ACCEPT}
          multiple
          hidden
          onChange={(e) => {
            add([...(e.target.files ?? [])]);
            e.target.value = "";
          }}
        />
        <textarea
          ref={box}
          rows={1}
          value={text}
          maxLength={2000}
          placeholder="Write a message"
          aria-label="Message"
          onChange={(e) => setText(e.target.value)}
          onPaste={(e) => {
            if (e.clipboardData.files.length) {
              e.preventDefault();
              add([...e.clipboardData.files]);
            }
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              void submit();
            }
          }}
        />
        <button className="icon-button send" disabled={!canSend} aria-label="Send">
          <SendHorizontal size={21} />
        </button>
      </div>
    </form>
  );
}
