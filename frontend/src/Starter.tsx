/** The buttons that begin a chat: pick an order, then pick what's wrong. */
import { ArrowLeft, Camera, IndianRupee, MapPin, MessageCircle, Undo2 } from "lucide-react";
import { type FormEvent, useState } from "react";
import type { Order } from "./api";
import { Bill } from "./parts";
import { money, total } from "./text";

const GENERAL = ["How long does express delivery take?", "Can I pay cash on delivery?", "How do I become a Gold member?", "Do you ship outside India?"];
type Step = "topics" | "return" | "damaged" | "refund";

type Props = {
  orders: Order[];
  order: Order | null;
  busy: boolean;
  onOrder: (order: Order | null) => void;
  onAsk: (text: string) => void;
  onWrite: (text: string, withFiles: boolean) => void;
};

export function RefundForm({ order, busy, onAsk }: { order: Order; busy: boolean; onAsk: (text: string) => void }) {
  const [amount, setAmount] = useState("");
  const most = total(order);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    onAsk(`I want a refund of ${Number(amount)} rupees for ${order.order_id}`);
  };
  return (
    <form className="refund-form" onSubmit={submit}>
      <label htmlFor="refund-amount">How much, up to {money(most)}?</label>
      <div>
        <span className="rupee">₹</span>
        <input id="refund-amount" type="number" inputMode="numeric" min={1} max={most} step={1} value={amount} onChange={(e) => setAmount(e.target.value)} required autoFocus />
        <button className="button main" disabled={busy}>Ask for refund</button>
      </div>
      <div className="amounts">
        {order.items.map((i) => (
          <button type="button" key={i.name} className="chip" onClick={() => setAmount(String(i.price))}>
            {i.name}, {money(i.price)}
          </button>
        ))}
      </div>
    </form>
  );
}

export function Starter({ orders, order, busy, onOrder, onAsk, onWrite }: Props) {
  const [step, setStep] = useState<Step>("topics");
  if (!order) {
    return (
      <div className="starter">
        <h1>Which order can we help with?</h1>
        <div className="order-choices">
          {orders.map((o) => (
            <button key={o.order_id} className="order-choice" onClick={() => onOrder(o)} aria-label={`Get help with ${o.order_id}`}>
              <Bill order={o} />
            </button>
          ))}
        </div>
        <h2>Or ask about something else</h2>
        <div className="chips">
          {GENERAL.map((q) => (
            <button key={q} className="chip" disabled={busy} onClick={() => onAsk(q)}>{q}</button>
          ))}
        </div>
      </div>
    );
  }

  const back = () => (step === "topics" ? onOrder(null) : setStep("topics"));
  const TITLES = { topics: "What do you need?", return: "What do you want to return?", damaged: "What arrived damaged or wrong?", refund: "Ask for a refund" };
  const items = (choose: (name: string) => void) => (
    <div className="options">
      {order.items.map((i) => (
        <button key={i.name} className="option" disabled={busy} onClick={() => choose(i.name)}>
          <strong>{i.name}</strong>
          <span>{money(i.price)}</span>
        </button>
      ))}
    </div>
  );
  return (
    <div className="starter with-order">
      <button className="link-button" onClick={back}>
        <ArrowLeft size={18} aria-hidden /> {step === "topics" ? "All orders" : "Back"}
      </button>
      <h1>{TITLES[step]}</h1>
      {step === "topics" && (
        <div className="options">
          <button className="option" disabled={busy} onClick={() => onAsk(`Where is my order ${order.order_id}?`)}>
            <MapPin size={22} aria-hidden /> <strong>Find my order</strong> <span>See its status and delivery</span>
          </button>
          <button className="option" onClick={() => setStep("return")}>
            <Undo2 size={22} aria-hidden /> <strong>Return an item</strong> <span>Check if it can go back</span>
          </button>
          <button className="option" onClick={() => setStep("damaged")}>
            <Camera size={22} aria-hidden /> <strong>Damaged or wrong item</strong> <span>Send a photo or video</span>
          </button>
          <button className="option" onClick={() => setStep("refund")}>
            <IndianRupee size={22} aria-hidden /> <strong>Ask for a refund</strong> <span>Large ones go to a manager</span>
          </button>
          <button className="option" onClick={() => onWrite(`About ${order.order_id}: `, false)}>
            <MessageCircle size={22} aria-hidden /> <strong>Something else</strong> <span>Write it yourself</span>
          </button>
        </div>
      )}
      {step === "return" && items((name) => onAsk(`Can I return the ${name} from ${order.order_id}?`))}
      {step === "damaged" && items((name) => onWrite(`The ${name} from ${order.order_id} arrived damaged.`, true))}
      {step === "refund" && <RefundForm order={order} busy={busy} onAsk={onAsk} />}
    </div>
  );
}
