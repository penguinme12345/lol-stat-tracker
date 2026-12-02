import { AlertTriangle } from "lucide-react";
import { useState, type ReactNode } from "react";
import { championIcon, itemIcon, useDDragonVersion } from "../lib/ddragon";

export function cx(...classes: (string | false | null | undefined)[]) {
  return classes.filter(Boolean).join(" ");
}

export function Card({ title, action, children, className }: { title?: ReactNode; action?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cx("rounded-xl border border-border bg-surface p-4 sm:p-5", className)}>
      {(title || action) && (
        <header className="mb-4 flex items-center justify-between gap-3">
          {title && <h2 className="text-base font-semibold">{title}</h2>}
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: ReactNode; tone?: "win" | "loss" | "gold" }) {
  return (
    <div className="rounded-lg border border-border bg-surface-2 p-3">
      <div className="text-xs text-muted">{label}</div>
      <div
        className={cx(
          "tabular mt-1 text-2xl font-bold",
          tone === "win" && "text-win",
          tone === "loss" && "text-loss",
          tone === "gold" && "text-gold-soft",
        )}
      >
        {value}
      </div>
      {hint && <div className="mt-0.5 text-xs text-muted">{hint}</div>}
    </div>
  );
}

export function Badge({ children, tone = "neutral", title }: { children: ReactNode; tone?: "neutral" | "win" | "loss" | "gold"; title?: string }) {
  return (
    <span
      title={title}
      className={cx(
        "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-medium",
        tone === "neutral" && "border-border text-muted",
        tone === "win" && "border-win/40 bg-win/10 text-win",
        tone === "loss" && "border-loss/40 bg-loss/10 text-loss",
        tone === "gold" && "border-gold/40 bg-gold/10 text-gold-soft",
      )}
    >
      {children}
    </span>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cx("animate-pulse rounded-md bg-surface-2", className)} />;
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-xl border border-dashed border-border p-8 text-center">
      <div className="font-medium">{title}</div>
      {children && <div className="mt-1 text-sm text-muted">{children}</div>}
    </div>
  );
}

export function ErrorState({ error }: { error: unknown }) {
  const message = error instanceof Error ? error.message : "Something went wrong.";
  return (
    <div role="alert" className="flex items-start gap-2 rounded-xl border border-loss/40 bg-loss/10 p-4 text-sm text-loss">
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
        className={cx("grid shrink-0 place-items-center rounded-md bg-surface-2 text-xs font-bold text-muted", className)}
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
      className={cx("shrink-0 rounded-md", className)}
    />
  );
}

export function ItemIcon({ itemId, size = 24 }: { itemId: number; size?: number }) {
  const version = useDDragonVersion();
  if (!itemId) return <div style={{ width: size, height: size }} className="rounded bg-surface-2" />;
  return <img src={itemIcon(version, itemId)} alt={`Item ${itemId}`} width={size} height={size} loading="lazy" className="rounded" />;
}

export function ResultChip({ win }: { win: boolean }) {
  return (
    <span
      className={cx(
        "inline-grid size-6 place-items-center rounded text-xs font-bold",
        win ? "bg-win/15 text-win" : "bg-loss/15 text-loss",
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
    <div className={cx("h-2 overflow-hidden rounded-full bg-surface-2", className)} role="progressbar" aria-valuenow={value} aria-valuemax={max}>
      <div className="h-full rounded-full bg-gold transition-all" style={{ width: `${pct}%` }} />
    </div>
  );
}
