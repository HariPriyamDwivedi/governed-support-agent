import { ArrowLeft, Check, IndianRupee, Ticket, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import type { Case, CaseDetail, Session } from "./api";
import { Bill, Prose, SentFiles, usePolling } from "./parts";
import { caseTitle, money, when } from "./text";

const RESULT = { open: "Waiting", approved: "Approved", rejected: "Rejected", answered: "Answered" };
const QUICK = [
  ["Send a replacement", "Thanks for the photo. We'll send you a replacement, and you don't need to return the damaged item."],
  ["Ask for another photo", "Thanks for getting in touch. Could you send one more photo that shows the problem and the packaging?"],
  ["Not covered", "Thanks for sending this. We've checked it, and our policy doesn't cover this one."],
] as const;

function Decision({ found, onDecide }: { found: CaseDetail; onDecide: (d: "approve" | "reject") => Promise<void> }) {
  const [asking, setAsking] = useState<"approve" | "reject" | null>(null);
  const [busy, setBusy] = useState(false);
  const amount = money(found.amount ?? 0);
  if (!asking) {
    return (
      <div className="decision">
        <button className="button yes" onClick={() => setAsking("approve")}><Check size={18} aria-hidden /> Approve {amount}</button>
        <button className="button no" onClick={() => setAsking("reject")}><X size={18} aria-hidden /> Reject</button>
      </div>
    );
  }
  const yes = asking === "approve";
  return (
    <div className="decision asking" role="group" aria-label="Confirm">
      <p>{yes ? `Approve ${amount} for ${found.order_id}?` : `Reject ${amount} for ${found.order_id}?`} The customer is told straight away, and this can't be undone.</p>
      <button
        className={`button ${yes ? "yes" : "no solid"}`}
        disabled={busy}
        autoFocus
        onClick={async () => {
          setBusy(true);
          await onDecide(asking);
          setBusy(false);
        }}
      >
        {busy ? "Saving…" : yes ? "Yes, approve" : "Yes, reject"}
      </button>
      <button className="button" disabled={busy} onClick={() => setAsking(null)}>Cancel</button>
    </div>
  );
}

function Answer({ onReply }: { onReply: (message: string) => Promise<void> }) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  return (
    <form
      className="answer"
      onSubmit={async (e) => {
        e.preventDefault();
        setBusy(true);
        await onReply(text.trim());
        setBusy(false);
      }}
    >
      <div className="chips">
        {QUICK.map(([label, message]) => (
          <button type="button" className="chip" key={label} onClick={() => setText(message)}>{label}</button>
        ))}
      </div>
      <textarea rows={3} maxLength={1000} value={text} onChange={(e) => setText(e.target.value)} placeholder="Write to the customer" aria-label="Reply to the customer" />
      <button className="button main" disabled={busy || !text.trim()}>{busy ? "Sending…" : "Send and close ticket"}</button>
    </form>
  );
}

function CaseView({ session, found, onBack, onDone }: { session: Session; found: CaseDetail; onBack: () => void; onDone: () => Promise<void> }) {
  const [error, setError] = useState("");
  const files = found.messages.flatMap((m) => m.files);
  const act = async (work: () => Promise<unknown>) => {
    setError("");
    try {
      await work();
    } catch (e) {
      const status = (e as { status?: number }).status;
      setError(status === 409 ? "Someone else has already dealt with this one." : (e as Error).message);
    }
    await onDone().catch(() => {});
  };
  return (
    <main className="case">
      <button className="link-button only-small" onClick={onBack}><ArrowLeft size={18} aria-hidden /> All requests</button>
      <div className="case-head">
        <h1>{caseTitle(found)}</h1>
        <span className={`stamp ${found.status === "open" ? "waiting" : found.status}`}>{RESULT[found.status]}</span>
      </div>
      <p className="case-sub">
        Customer {found.customer_id}, asked {when(found.opened_at)}
        {found.closed_by && `. ${RESULT[found.status]} by ${found.closed_by} ${when(found.closed_at ?? 0)}`}
        {found.kind === "refund" && found.ref && `. Saved as ${found.ref}`}
      </p>

      <div className="case-grid">
        <div>
          <section>
            <h2>What the customer sent</h2>
            {files.length ? <SentFiles session={session} files={files} /> : <p className="quiet">No photos, videos or PDFs.</p>}
          </section>
          <section>
            <h2>The chat</h2>
            <div className="transcript">
              {found.messages.map((m) => (
                <article key={m.message_id} className={`message ${m.role}`}>
                  <header>
                    {{ customer: "Customer", agent: "Assistant", staff: m.author ?? "Support" }[m.role]} <time>{when(m.at)}</time>
                  </header>
                  <Prose text={m.body} />
                </article>
              ))}
            </div>
            <p className="quiet">Phone numbers, names and addresses in messages are hidden from you and from the assistant.</p>
          </section>
        </div>
        <div className="case-side">
          {found.order && <Bill order={found.order} />}
          {error && <p className="problem" role="alert">{error}</p>}
          {found.status === "open" &&
            (found.kind === "refund" ? (
              <Decision found={found} onDecide={(d) => act(() => session.decide(found.thread_id, d))} />
            ) : (
              <Answer onReply={(message) => act(() => session.reply(found.case_id, message))} />
            ))}
        </div>
      </div>
    </main>
  );
}

export function Manager({ session }: { session: Session }) {
  const [tab, setTab] = useState<"open" | "closed">("open");
  const [cases, setCases] = useState<Case[] | null>(null);
  const [waiting, setWaiting] = useState(0);
  const [selected, setSelected] = useState<string | null>(null);
  const [found, setFound] = useState<CaseDetail | null>(null);
  const [error, setError] = useState("");
  const showing = useRef({ tab, selected });
  showing.current = { tab, selected };

  const refresh = useCallback(async () => {
    const asked = showing.current;
    try {
      const open = await session.cases("open");
      const [list, detail] = await Promise.all([
        asked.tab === "open" ? open : session.cases("closed"),
        asked.selected ? session.case(asked.selected) : null,
      ]);
      setWaiting(open.length);
      setError("");
      // The person may have clicked elsewhere while this was loading.
      if (showing.current.tab === asked.tab) setCases(list);
      if (showing.current.selected === asked.selected) setFound(detail);
    } catch (e) {
      setError((e as Error).message);
    }
  }, [session]);
  usePolling(refresh, 4);
  useEffect(() => void refresh(), [tab, selected, refresh]);

  return (
    <div className={`desk ${selected ? "has-case" : ""}`}>
      <aside className="queue">
        <div className="tabs" role="tablist">
          <button role="tab" aria-selected={tab === "open"} onClick={() => { setCases(null); setTab("open"); }}>Waiting{waiting > 0 && ` (${waiting})`}</button>
          <button role="tab" aria-selected={tab === "closed"} onClick={() => { setCases(null); setTab("closed"); }}>Done</button>
        </div>
        {error && <p className="problem" role="alert">{error}</p>}
        <ul>
          {cases?.map((c) => (
            <li key={c.case_id}>
              <button className={c.case_id === selected ? "on" : ""} aria-current={c.case_id === selected} onClick={() => { setFound(null); setSelected(c.case_id); }}>
                {c.kind === "refund" ? <IndianRupee size={20} aria-hidden /> : <Ticket size={20} aria-hidden />}
                <span className="queue-main">
                  <strong>{caseTitle(c)}</strong>
                  <Prose text={c.question} />
                </span>
                <span className="chat-when">{c.status === "open" ? when(c.opened_at) : <span className={`stamp ${c.status}`}>{RESULT[c.status]}</span>}</span>
              </button>
            </li>
          ))}
        </ul>
        {cases?.length === 0 && <p className="quiet">{tab === "open" ? "Nothing is waiting. New refunds and tickets show up here on their own." : "Nothing decided yet."}</p>}
      </aside>
      {selected && found ? (
        <CaseView key={found.case_id + found.status} session={session} found={found} onBack={() => setSelected(null)} onDone={refresh} />
      ) : (
        <main className="case empty"><p>{selected ? "Opening…" : "Pick a request to see the order, the proof and the chat."}</p></main>
      )}
    </div>
  );
}
