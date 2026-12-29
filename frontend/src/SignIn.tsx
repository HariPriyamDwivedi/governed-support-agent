import { type FormEvent, useEffect, useState } from "react";
import { type DemoAccount, demoAccounts, type Me, signIn } from "./api";

export function SignIn({ notice, onSignedIn }: { notice: string; onSignedIn: (me: Me) => void }) {
  const [people, setPeople] = useState<DemoAccount[]>([]);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    demoAccounts().then(setPeople, () => setError("Sign-in isn't available. Check that the service is running with demo sign-in on."));
  }, []);

  async function enter(name: string, secret: string) {
    setBusy(true);
    setError("");
    try {
      onSignedIn(await signIn(name, secret));
    } catch (e) {
      const text = (e as Error).message;
      setError(text === "wrong name or password" ? "That name and password don't match. Try again." : text);
      setBusy(false);
    }
  }
  const submit = (e: FormEvent) => {
    e.preventDefault();
    void enter(username, password);
  };
  const group = (role: DemoAccount["role"]) => people.filter((p) => p.role === role);

  return (
    <div className="door">
      <div className="signboard">
        <div>
          <p className="sign-hindi" lang="hi">किराना कार्ट</p>
          <h1>Kirana Cart</h1>
        </div>
        <p>Help with orders, returns and refunds</p>
      </div>
      <main className="door-main">
        <form onSubmit={submit}>
          <h2>Sign in</h2>
          {(error || notice) && <p className="problem" role="alert">{error || notice}</p>}
          <label>
            Username
            <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" autoCapitalize="none" required />
          </label>
          <label>
            Password
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" required />
          </label>
          <button className="button main" disabled={busy}>{busy ? "Signing in…" : "Sign in"}</button>
        </form>
        {people.length > 0 && (
          <section className="people">
            <h2>Or try it as</h2>
            {(["customer", "approver"] as const).map((role) => (
              <div key={role}>
                <h3>{role === "customer" ? "A customer" : "The manager"}</h3>
                {group(role).map((p) => (
                  <button key={p.id} className="person" disabled={busy} onClick={() => void enter(p.username, p.password)}>
                    <strong>{p.name}</strong>
                    <span>{p.about}</span>
                  </button>
                ))}
              </div>
            ))}
          </section>
        )}
      </main>
    </div>
  );
}
