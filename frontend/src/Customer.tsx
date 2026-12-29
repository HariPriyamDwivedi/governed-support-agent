import { Check, Clock, IndianRupee, Paperclip, Plus, Ticket, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import type { Conversation, FileInfo, Message, Order, Session } from "./api";
import { Composer, type ComposerHandle } from "./Composer";
import { Bill, Prose, SentFiles, usePolling } from "./parts";
import { RefundForm, Starter } from "./Starter";
import { openTicket, orderIn, refundState, when } from "./text";

const STEPS = {
  waiting: ["done", "now", "next"],
  approved: ["done", "done", "done"],
  rejected: ["done", "done", "no"],
} as const;

function RefundCard({ state, reference }: { state: keyof typeof STEPS; reference: string | null }) {
  const labels = ["You asked", state === "waiting" ? "A manager is deciding" : "A manager decided"];
  labels.push(state === "approved" ? "Approved" : state === "rejected" ? "Not approved" : "You'll see the answer here");
  return (
    <div className={`card refund ${state}`}>
      <strong>{reference ? `Refund ${reference}` : "Your refund"}</strong>
      <ol className="steps">
        {labels.map((label, i) => {
          const at = STEPS[state][i]!;
          return (
            <li key={label} className={at}>
              <span className="dot">{at === "done" ? <Check size={14} /> : at === "no" ? <X size={14} /> : at === "now" ? <Clock size={14} /> : null}</span>
              {label}
            </li>
          );
        })}
      </ol>
    </div>
  );
}

function Bubble({ session, message, refund, answered }: { session: Session; message: Message; refund: ReturnType<typeof refundState>; answered: boolean }) {
  const from = { customer: "You", agent: "Kirana Cart", staff: message.author ?? "Support" }[message.role];
  return (
    <article className={`message ${message.role}`}>
      <header>
        {from}
        {message.role === "staff" && <span className="tag">Support team</span>}
        <time>{when(message.at)}</time>
      </header>
      <Prose text={message.body} />
      <SentFiles session={session} files={message.files} />
      {refund?.at === message.message_id && <RefundCard state={refund.state} reference={message.refund_request_id} />}
      {message.refund_request_id && refund?.at !== message.message_id && (
        <div className="card">
          <IndianRupee size={20} aria-hidden />
          <span><strong>Refund request {message.refund_request_id}</strong> Saved for our support team to review.</span>
        </div>
      )}
      {message.ticket_id && (
        <div className="card">
          <Ticket size={20} aria-hidden />
          <span><strong>Ticket {message.ticket_id}</strong> {answered ? "Our team has replied." : "Someone from our team will reply in this chat."}</span>
        </div>
      )}
    </article>
  );
}

export function Customer({ session }: { session: Session }) {
  const [orders, setOrders] = useState<Order[]>([]);
  const [chats, setChats] = useState<Conversation[]>([]);
  const [thread, setThread] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [picked, setPicked] = useState<Order | null>(null);
  const [sending, setSending] = useState<{ text: string; files: FileInfo[] } | null>(null);
  const [step, setStep] = useState("");
  const [error, setError] = useState("");
  const [refunding, setRefunding] = useState(false);
  const composer = useRef<ComposerHandle>(null);
  const end = useRef<HTMLDivElement>(null);
  const current = useRef(thread); // what's on screen when a slow answer arrives

  useEffect(() => {
    session.orders().then(setOrders, (e: Error) => setError(e.message));
  }, [session]);

  const refresh = useCallback(async () => {
    const open = current.current;
    const [list, latest] = await Promise.all([session.conversations(), open ? session.messages(open) : []]);
    setChats(list);
    if (current.current === open) setMessages(latest);
  }, [session]);
  usePolling(refresh, 4, !sending);

  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [messages.length, sending, refunding, thread]);

  function open(id: string | null) {
    current.current = id;
    setThread(id);
    setMessages([]);
    setPicked(null);
    setError("");
    setRefunding(false);
    void refresh().catch((e: Error) => setError(e.message));
  }

  async function send(text: string, files: FileInfo[]): Promise<boolean> {
    if (sending) return false;
    setSending({ text, files });
    setStep("Sending");
    setError("");
    setRefunding(false);
    try {
      const id = await session.send(text, files.map((f) => f.file_id), thread, setStep);
      current.current = id;
      setThread(id);
      await refresh();
      return true;
    } catch (e) {
      setError((e as Error).message);
      return false;
    } finally {
      setSending(null);
    }
  }
  const ask = (text: string) => void send(text, []);

  const named = orderIn(messages);
  const order = orders.find((o) => o.order_id === named) ?? picked;
  const refund = refundState(messages);
  const starting = !thread && !sending;
  const waiting = refund?.state === "waiting";

  return (
    <div className="helpdesk">
      <aside className="chats">
        <button className="button new-chat" onClick={() => open(null)} disabled={!!sending}>
          <Plus size={18} aria-hidden /> New chat
        </button>
        {chats.length > 0 && <h2>Your chats</h2>}
        <ul>
          {chats.map((c) => (
            <li key={c.thread_id}>
              <button className={c.thread_id === thread ? "on" : ""} aria-current={c.thread_id === thread} onClick={() => open(c.thread_id)} disabled={!!sending}>
                <span className="chat-title">{c.title}</span>
                <span className="chat-when">{c.waiting ? <span className="stamp waiting">With our team</span> : when(c.updated_at)}</span>
              </button>
            </li>
          ))}
        </ul>
      </aside>

      <main className="chat">
        <div className="chat-scroll">
          {starting ? (
            <Starter
              key={picked?.order_id ?? "none"}
              orders={orders}
              order={picked}
              busy={!!sending}
              onOrder={setPicked}
              onAsk={ask}
              onWrite={(text, withFiles) => {
                composer.current?.fill(text);
                if (withFiles) composer.current?.pickFiles();
              }}
            />
          ) : (
            <div className="log" role="log" aria-live="polite">
              {messages.map((m) => (
                <Bubble key={m.message_id} session={session} message={m} refund={refund} answered={!openTicket(messages)} />
              ))}
              {sending && (
                <>
                  <article className="message customer">
                    <header>You</header>
                    <Prose text={sending.text} />
                    <SentFiles session={session} files={sending.files} />
                  </article>
                  <p className="working" role="status"><span className="spinner" aria-hidden />{step}…</p>
                </>
              )}
              {!sending && messages.length > 0 && (
                <div className="chips next">
                  <button className="chip" onClick={() => composer.current?.pickFiles()}>
                    <Paperclip size={16} aria-hidden /> {waiting ? "Add proof for the manager" : "Add a photo, video or PDF"}
                  </button>
                  {order && !waiting && !refunding && (
                    <button className="chip" onClick={() => setRefunding(true)}><IndianRupee size={16} aria-hidden /> Ask for a refund</button>
                  )}
                </div>
              )}
              {refunding && order && <RefundForm order={order} busy={!!sending} onAsk={ask} />}
            </div>
          )}
          <div ref={end} />
        </div>
        {error && <p className="problem" role="alert">{error}</p>}
        <Composer ref={composer} session={session} busy={!!sending} onSend={send} />
      </main>

      {order && (
        <aside className="this-order">
          <h2>This order</h2>
          <Bill order={order} />
        </aside>
      )}
    </div>
  );
}
