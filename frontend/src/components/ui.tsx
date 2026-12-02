import { AlertTriangle } from "lucide-react";
import { useState, type ReactNode } from "react";
import { championIcon, championSplash, itemIcon, useDDragonVersion } from "../lib/ddragon";

export function cx(...classes: (string | false | null | undefined)[]) {
  return classes.filter(Boolean).join(" ");
}

/** Small monospace label used for card titles, stat labels and column headers. */
export function Label({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cx("font-mono text-[11px] lowercase tracking-wide text-muted", className)}>{children}</div>;
}

export function Card({ title, action, children, className }: { title?: ReactNode; action?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cx("rounded-sm border border-border bg-surface p-4 sm:p-5", className)}>
      {(title || action) && (
        <header className="mb-4 flex items-center justify-between gap-3 border-b border-border pb-3">
          {title && <h2 className="card-label font-mono text-xs lowercase tracking-wide text-muted">{title}</h2>}
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

/** A row of key numbers, ruled like a ledger rather than boxed. */
export function StatStrip({ children }: { children: ReactNode }) {
  return (
    <div className="grid grid-cols-2 gap-px overflow-hidden rounded-sm border border-border bg-border md:grid-cols-4 [&>*]:bg-bg">
      {children}
    </div>
  );
}

export function Stat({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: ReactNode; tone?: "win" | "loss" | "gold" }) {
  return (
    <div className="px-3 py-3 sm:px-4 sm:py-4">
      <Label>{label}</Label>
      <div
        className={cx(
          "tabular mt-1.5 text-[28px] leading-none font-medium tracking-tight",
          tone === "win" && "text-win",
          tone === "loss" && "text-loss",
          tone === "gold" && "text-accent",
        )}
      >
        {value}
      </div>
      {hint && <div className="mt-1.5 text-xs text-muted">{hint}</div>}
    </div>
  );
}

export function Badge({ children, tone = "neutral", title }: { children: ReactNode; tone?: "neutral" | "win" | "loss" | "gold"; title?: string }) {
  return (
    <span
      title={title}
      className={cx(
        "inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 font-mono text-[11px] lowercase",
        tone === "neutral" && "border-border-strong text-muted",
        tone === "win" && "border-win/35 text-win",
        tone === "loss" && "border-loss/35 text-loss",
        tone === "gold" && "border-accent/40 text-accent",
      )}
    >
      {children}
    </span>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cx("animate-pulse rounded-sm bg-surface-2", className)} />;
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-sm border border-dashed border-border-strong p-8 text-center">
      <div className="font-medium">{title}</div>
      {children && <div className="mt-1 text-sm text-muted">{children}</div>}
    </div>
  );
}

export function ErrorState({ error }: { error: unknown }) {
  const message = error instanceof Error ? error.message : "Something went wrong.";
  return (
    <div role="alert" className="flex items-start gap-2 rounded-sm border border-loss/40 p-4 text-sm text-loss">
      <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden />
      <span>{message}</span>
    </div>
  );
}

export function ChampionIcon({ champion, size = 40, className }: { champion: string; size?: number; className?: string }) {
  const version = useDDragonVersion();
  const [failed, setFailed] = useState(false);
  if (failed || !champion) {
    return (
      <div
        style={{ width: size, height: size }}
        className={cx("grid shrink-0 place-items-center rounded-sm bg-surface-2 font-mono text-xs text-muted", className)}
        aria-label={champion}
      >
        {champion?.slice(0, 2) ?? "?"}
      </div>
    );
  }
  return (
    <img
      src={championIcon(version, champion)}
      alt={champion}
      width={size}
      height={size}
      loading="lazy"
      onError={() => setFailed(true)}
      className={cx("shrink-0 rounded-sm", className)}
    />
  );
}

export function ItemIcon({ itemId, size = 24 }: { itemId: number; size?: number }) {
  const version = useDDragonVersion();
  if (!itemId) return <div style={{ width: size, height: size }} className="rounded-sm border border-border bg-surface-2" />;
  return <img src={itemIcon(version, itemId)} alt={`Item ${itemId}`} width={size} height={size} loading="lazy" className="rounded-sm" />;
}

export function ResultChip({ win }: { win: boolean }) {
  return (
    <span
      className={cx(
        "inline-grid h-6 w-5 place-items-center rounded-sm font-mono text-[11px] font-medium",
        win ? "bg-win text-bg" : "border border-loss/50 text-loss",
      )}
      aria-label={win ? "Win" : "Loss"}
    >
      {win ? "W" : "L"}
    </span>
  );
}

export function ProgressBar({ value, max, className }: { value: number; max: number; className?: string }) {
  const pct = max > 0 ? Math.min(100, (value / max) * 100) : 0;
  return (
    <div className={cx("h-1 overflow-hidden bg-border", className)} role="progressbar" aria-valuenow={value} aria-valuemax={max}>
      <div className="h-full bg-accent transition-all" style={{ width: `${pct}%` }} />
    </div>
  );
}

/** Champion splash art behind a header, muted and faded so text stays readable. Hidden if the image fails. */
export function ChampionBackdrop({ champion, className }: { champion?: string | null; className?: string }) {
  const [failed, setFailed] = useState(false);
  if (!champion || failed) return null;
  return (
    <img
      src={championSplash(champion)}
      alt=""
      aria-hidden
      onError={() => setFailed(true)}
      className={cx("art-backdrop pointer-events-none absolute inset-y-0 right-0 h-full w-full object-cover object-[70%_20%] sm:w-3/4", className)}
    />
  );
}
