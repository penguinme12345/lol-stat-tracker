import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { cx } from "./ui";

/**
 * A label that explains itself: hover or focus on desktop, tap on a phone. The panel stays inside the screen.
 * Use for every gamified label (titles, class, game tags, wheel spokes) so each one says what it is and why.
 */
/** `wide` makes the trigger fill its container (for whole rows and tiles). */
export function Tip({ children, content, className, wide = false }: { children: ReactNode; content: ReactNode; className?: string; wide?: boolean }) {
  const [open, setOpen] = useState(false);
  const [hover, setHover] = useState(false);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);
  const root = useRef<HTMLSpanElement>(null);
  const panel = useRef<HTMLSpanElement>(null);
  const id = useId();
  const shown = open || hover;

  // Tap outside (or Escape) closes a tapped-open panel.
  useEffect(() => {
    if (!open) return;
    const away = (e: Event) => {
      const target = e.target as Node;
      if (!root.current?.contains(target) && !panel.current?.contains(target)) setOpen(false);
    };
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("pointerdown", away);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("pointerdown", away);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);

  // The panel lives in <body> (so cards that clip their overflow can't cut it off) with a fixed position:
  // below the label, or above it near the bottom of the screen, and nudged sideways to stay on screen.
  const place = useCallback(() => {
    const anchor = root.current?.getBoundingClientRect();
    const box = panel.current?.getBoundingClientRect();
    if (!anchor || !box) return;
    const margin = 8;
    const width = document.documentElement.clientWidth;
    const left = Math.min(Math.max(margin, anchor.left), width - box.width - margin);
    const below = anchor.bottom + 6;
    const top = below + box.height > window.innerHeight - margin && anchor.top - box.height - 6 > margin ? anchor.top - box.height - 6 : below;
    setPos({ left, top });
  }, []);

  useLayoutEffect(() => {
    if (!shown) {
      setPos(null);
      return;
    }
    place();
    window.addEventListener("scroll", place, true);
    window.addEventListener("resize", place);
    return () => {
      window.removeEventListener("scroll", place, true);
      window.removeEventListener("resize", place);
    };
  }, [shown, place]);

  return (
    <span
      ref={root}
      className={cx("relative", wide ? "flex w-full min-w-0" : "inline-flex", className)}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
    >
      <button
        type="button"
        aria-describedby={shown ? id : undefined}
        aria-expanded={shown}
        onClick={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        onFocus={() => setHover(true)}
        onBlur={() => setHover(false)}
        className={cx("cursor-help text-left", wide ? "flex w-full min-w-0 flex-col" : "inline-flex")}
      >
        {children}
      </button>
      {shown &&
        createPortal(
          <span
            ref={panel}
            id={id}
            role="tooltip"
            style={{ position: "fixed", left: pos?.left ?? -9999, top: pos?.top ?? 0, visibility: pos ? "visible" : "hidden" }}
            className="z-50 block w-72 max-w-[calc(100vw-1rem)] rounded-sm border border-border-strong bg-surface-2 p-3 text-left text-xs leading-relaxed font-normal normal-case text-text shadow-xl shadow-black/50"
            onPointerDown={(e) => e.stopPropagation()}
          >
            {content}
          </span>,
          document.body,
        )}
    </span>
  );
}

/** Standard body for a Tip: heading, what it is, and the player's number against the bar. */
export function TipBody({
  title,
  kicker,
  what,
  rows,
  note,
}: {
  title: ReactNode;
  kicker?: ReactNode;
  what: ReactNode;
  rows?: [string, ReactNode][];
  note?: ReactNode;
}) {
  return (
    <span className="block">
      <span className="flex items-baseline justify-between gap-2">
        <span className="text-sm font-medium">{title}</span>
        {kicker && <span className="font-mono text-[10px] lowercase text-faint">{kicker}</span>}
      </span>
      <span className="mt-1 block text-muted">{what}</span>
      {rows && rows.length > 0 && (
        <span className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 font-mono text-[11px]">
          {rows.map(([label, value]) => (
            <span key={label} className="contents">
              <span className="text-faint">{label}</span>
              <span className="text-text">{value}</span>
            </span>
          ))}
        </span>
      )}
      {note && <span className="mt-2 block text-[11px] text-faint">{note}</span>}
    </span>
  );
}
