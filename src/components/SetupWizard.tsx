import React, { useEffect, useState, useCallback } from "react";

interface HealthStatus {
  nim: boolean;
  gemini: boolean;
  webSearch: boolean;
  priceFeed: boolean;
  conversationMemory: number;
  activeSessions: number;
  version: string;
  uptime: number;
}

const SETUP_DONE_KEY = "ifa-setup-done";

interface SetupWizardProps {
  forceShow?: boolean;
  onClose?: () => void;
}

/**
 * Lightweight status banner — slides in from the top, auto-dismisses after 6 s.
 * Never blocks the UI. Shows only on first visit (or when forceShow=true).
 */
export function SetupWizard({ forceShow = false, onClose }: SetupWizardProps) {
  const [visible, setVisible] = useState(false);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [show, setShow] = useState(false); // controls CSS transition

  const dismiss = useCallback(() => {
    setShow(false);
    setTimeout(() => {
      setVisible(false);
      localStorage.setItem(SETUP_DONE_KEY, "1");
      onClose?.();
    }, 350);
  }, [onClose]);

  useEffect(() => {
    const alreadySeen = localStorage.getItem(SETUP_DONE_KEY);
    if (!forceShow && alreadySeen) return;

    setVisible(true);
    // Small delay so the slide-in feels intentional
    setTimeout(() => setShow(true), 60);

    // Fetch health silently — don't block UI
    fetch("/api/health")
      .then((r) => r.ok ? r.json() : null)
      .then((data) => data && setHealth(data))
      .catch(() => {});

    // Auto-dismiss after 6 s if user doesn't interact
    const timer = setTimeout(() => dismiss(), 6000);
    return () => clearTimeout(timer);
  }, [forceShow, dismiss]);

  if (!visible) return null;

  const nimOk    = health?.nim      ?? null;
  const searchOk = health?.webSearch ?? null;
  const priceOk  = health?.priceFeed ?? null;

  const dot = (ok: boolean | null) =>
    ok === null
      ? <span style={styles.dot("#6b7280")} />
      : ok
        ? <span style={styles.dot("#10b981")} />
        : <span style={styles.dot("#ef4444")} />;

  return (
    <div
      style={{
        ...styles.bar,
        opacity: show ? 1 : 0,
        transform: show ? "translateY(0)" : "translateY(-110%)",
      }}
      role="status"
      aria-live="polite"
    >
      {/* Left: service dots */}
      <div style={styles.left}>
        <span style={styles.brand}>⚡ Esoko AI</span>
        <span style={styles.divider}>·</span>
        {dot(nimOk)}
        <span style={styles.label}>NIM</span>
        <span style={styles.divider}>·</span>
        {dot(searchOk)}
        <span style={styles.label}>Search</span>
        <span style={styles.divider}>·</span>
        {dot(priceOk)}
        <span style={styles.label}>Prices</span>
        {health && (
          <>
            <span style={styles.divider}>·</span>
            <span style={styles.dim}>{health.activeSessions} sessions saved</span>
          </>
        )}
      </div>

      {/* Right: dismiss */}
      <button onClick={dismiss} style={styles.close} aria-label="Dismiss">✕</button>
    </div>
  );
}

const styles = {
  bar: {
    position: "fixed" as const,
    top: 0, left: 0, right: 0,
    zIndex: 9999,
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    padding: "8px 20px",
    background: "rgba(15,23,42,0.95)",
    backdropFilter: "blur(8px)",
    borderBottom: "1px solid rgba(99,102,241,0.25)",
    transition: "opacity 0.35s ease, transform 0.35s ease",
    boxShadow: "0 2px 12px rgba(0,0,0,0.4)",
  },
  left: {
    display: "flex",
    alignItems: "center",
    gap: "6px",
    fontSize: "12px",
    color: "#94a3b8",
    flexWrap: "wrap" as const,
  },
  brand: { color: "#a5b4fc", fontWeight: 600, letterSpacing: "-0.01em" },
  divider: { color: "#334155", userSelect: "none" as const },
  label: { color: "#64748b" },
  dim: { color: "#475569", fontStyle: "italic" as const },
  dot: (color: string): React.CSSProperties => ({
    display: "inline-block",
    width: 7, height: 7,
    borderRadius: "50%",
    background: color,
    flexShrink: 0,
  }),
  close: {
    background: "none",
    border: "none",
    color: "#475569",
    cursor: "pointer",
    fontSize: "13px",
    padding: "2px 6px",
    borderRadius: "4px",
    lineHeight: 1,
    transition: "color 0.15s",
    flexShrink: 0,
  },
};
