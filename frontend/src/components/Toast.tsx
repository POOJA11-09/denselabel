import { useCallback, useEffect, useState } from "react";

export function useToast() {
  const [msg, setMsg] = useState<{ text: string; error: boolean } | null>(null);
  useEffect(() => {
    if (!msg || msg.error) return; // errors stay until clicked, so a failed save is never missed
    const t = window.setTimeout(() => setMsg(null), 2500);
    return () => window.clearTimeout(t);
  }, [msg]);
  const show = useCallback((text: string, error = false) => setMsg({ text, error }), []);
  const node = msg ? (
    <div className={`toast ${msg.error ? "error" : ""}`} onClick={() => setMsg(null)} title={msg.error ? "Click to dismiss" : undefined}>
      {msg.text}
      {msg.error && <span style={{ marginLeft: 10, opacity: 0.8 }}>✕</span>}
    </div>
  ) : null;
  return { show, node };
}

export function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}
