import { LogOut } from "lucide-react";
import { useCallback, useMemo, useState } from "react";
import { type Me, Session } from "./api";
import { Customer } from "./Customer";
import { Manager } from "./Manager";
import { SignIn } from "./SignIn";

const KEY = "kirana-cart-me";

/** Kept for this browser tab only, so two tabs can be two people. */
function remembered(): Me | null {
  try {
    return JSON.parse(sessionStorage.getItem(KEY) ?? "null") as Me | null;
  } catch {
    return null;
  }
}

export function App() {
  const [me, setMe] = useState(remembered);
  const [notice, setNotice] = useState("");

  const signOut = useCallback((why = "") => {
    sessionStorage.removeItem(KEY);
    setNotice(why);
    setMe(null);
  }, []);
  const session = useMemo(() => me && new Session(me, () => signOut("You were signed out. Sign in again to carry on.")), [me, signOut]);

  if (!session) {
    return (
      <SignIn
        notice={notice}
        onSignedIn={(who) => {
          sessionStorage.setItem(KEY, JSON.stringify(who));
          setMe(who);
        }}
      />
    );
  }
  const manager = session.me.role === "approver";
  return (
    <div className="app">
      <header className="bar">
        <span className="wordmark">Kirana Cart</span>
        <span className="bar-place">{manager ? "Support desk" : "Help"}</span>
        <span className="bar-me">{session.me.name}</span>
        <button className="bar-button" onClick={() => signOut()}>
          <LogOut size={18} aria-hidden /> <span>Sign out</span>
        </button>
      </header>
      {manager ? <Manager session={session} /> : <Customer session={session} />}
    </div>
  );
}
