"use client";

import { Fragment, useEffect, useMemo, useState, type ReactNode } from "react";
import { useRouter } from "next/navigation";
import { AnimatePresence, motion } from "motion/react";
import { AlertCircle, ArrowRight, Check, Loader2, Monitor, ShieldCheck, Ticket, X } from "lucide-react";
import {
  AISLE_AFTER,
  CONVENIENCE_FEE,
  MAX_SEATS_PER_BOOKING,
  SEAT_COLUMNS,
  SEAT_ROWS,
  TIERS,
  bookingTotal,
  seatPrice,
  tierForRow,
  type SeatTier,
} from "@/lib/seats";
import { formatINR, formatTime, longDate } from "@/lib/format";

type Props = {
  showtimeId: number;
  basePrice: number;
  movie: { title: string; language: string; certificate: string; poster: string };
  theater: { name: string; city: string };
  startsAt: Date;
  screen: string;
  format: string;
  bookedSeats: string[];
};

const TIER_STYLES: Record<SeatTier, string> = {
  recliner: "border-violet-300/35 bg-violet-400/10 text-violet-100 hover:border-violet-300/80",
  gold: "border-gold/40 bg-gold/10 text-amber-100 hover:border-gold",
  classic: "border-white/15 bg-white/[0.04] text-white/70 hover:border-white/45",
};

const ROW_VARIANTS = {
  hidden: { opacity: 0, y: 10 },
  show: { opacity: 1, y: 0, transition: { duration: 0.4, ease: [0.22, 1, 0.36, 1] as const } },
};

export function SeatSelector(props: Props) {
  const { showtimeId, basePrice, movie, theater, startsAt, screen, format, bookedSeats } = props;
  const router = useRouter();

  const [selected, setSelected] = useState<string[]>([]);
  const [booked, setBooked] = useState<Set<string>>(() => new Set(bookedSeats));
  const [shakeSeat, setShakeSeat] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [status, setStatus] = useState<"idle" | "paying" | "done" | "failed">("idle");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [bookingCode, setBookingCode] = useState<string | null>(null);

  // Groups of rows by pricing tier for section headers.
  const tierGroups = useMemo(() => {
    const groups: { tier: SeatTier; rows: string[] }[] = [];
    for (const row of SEAT_ROWS) {
      const tier = tierForRow(row);
      const last = groups[groups.length - 1];
      if (last && last.tier === tier) last.rows.push(row);
      else groups.push({ tier, rows: [row] });
    }
    return groups;
  }, []);

  const breakdown = useMemo(() => {
    const byTier: Record<SeatTier, { count: number; amount: number }> = {
      recliner: { count: 0, amount: 0 },
      gold: { count: 0, amount: 0 },
      classic: { count: 0, amount: 0 },
    };
    for (const id of selected) {
      const tier = tierForRow(id.charAt(0));
      byTier[tier].count += 1;
      byTier[tier].amount += seatPrice(basePrice, id);
    }
    return byTier;
  }, [selected, basePrice]);

  const total = bookingTotal(basePrice, selected);

  // Close the review modal with Escape.
  useEffect(() => {
    if (!reviewOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && status !== "paying") closeReview();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [reviewOpen, status]); // eslint-disable-line react-hooks/exhaustive-deps

  // Auto-clear notices.
  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(null), 2600);
    return () => clearTimeout(t);
  }, [notice]);

  function toggleSeat(id: string) {
    if (booked.has(id)) {
      setShakeSeat(id);
      setTimeout(() => setShakeSeat(null), 500);
      return;
    }
    if (selected.includes(id)) {
      setSelected((prev) => prev.filter((s) => s !== id));
      return;
    }
    if (selected.length >= MAX_SEATS_PER_BOOKING) {
      setNotice(`You can book up to ${MAX_SEATS_PER_BOOKING} seats at a time.`);
      return;
    }
    setSelected((prev) => [...prev, id]);
  }

  function closeReview() {
    setReviewOpen(false);
    if (status === "done") return;
    setStatus("idle");
    setErrorMsg(null);
  }

  async function handlePay() {
    setStatus("paying");
    setErrorMsg(null);
    const started = Date.now();
    try {
      const res = await fetch("/api/bookings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ showtimeId, seats: selected }),
      });
      const data = await res.json().catch(() => ({}));
      // Keep the processing state visible long enough to feel deliberate.
      await new Promise((r) => setTimeout(r, Math.max(0, 1300 - (Date.now() - started))));

      if (!res.ok) {
        setStatus("failed");
        setErrorMsg(data.error ?? "Something went wrong. Please try again.");
        if (Array.isArray(data.conflicts) && data.conflicts.length) {
          const conflicts: string[] = data.conflicts;
          setBooked((prev) => new Set([...prev, ...conflicts]));
          setSelected((prev) => prev.filter((s) => !conflicts.includes(s)));
          router.refresh();
        }
        return;
      }
      setBookingCode(data.code);
      setStatus("done");
    } catch {
      setStatus("failed");
      setErrorMsg("Network error. Please check your connection and try again.");
    }
  }

  const seatCount = selected.length;

  return (
    <div className="relative">
      <div className="grid gap-10 lg:grid-cols-[1fr_320px]">
        {/* Seat map */}
        <motion.section
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, ease: [0.22, 1, 0.36, 1] }}
          className="glass relative overflow-hidden rounded-[32px] p-5 sm:p-10"
        >
          <div
            className="pointer-events-none absolute inset-x-0 top-0 h-40 bg-gradient-to-b from-gold/[0.07] to-transparent"
            aria-hidden
          />

          {/* Screen */}
          <div className="relative mx-auto mb-10 max-w-xl">
            <motion.svg
              viewBox="0 0 400 40"
              className="w-full overflow-visible"
              initial={{ scaleX: 0.7, opacity: 0 }}
              animate={{ scaleX: 1, opacity: 1 }}
              transition={{ duration: 1, delay: 0.2, ease: [0.22, 1, 0.36, 1] }}
            >
              <path d="M 10 28 Q 200 2 390 28" fill="none" stroke="url(#screenGrad)" strokeWidth="3" strokeLinecap="round" />
              <path d="M 40 34 Q 200 14 360 34" fill="none" stroke="rgba(247,193,92,0.25)" strokeWidth="10" strokeLinecap="round" className="blur-[3px]" />
              <defs>
                <linearGradient id="screenGrad" x1="0" x2="1">
                  <stop offset="0%" stopColor="rgba(247,193,92,0)" />
                  <stop offset="50%" stopColor="#f7c15c" />
                  <stop offset="100%" stopColor="rgba(247,193,92,0)" />
                </linearGradient>
              </defs>
            </motion.svg>
            <div className="mt-2 flex items-center justify-center gap-2 text-[11px] font-semibold uppercase tracking-[0.4em] text-white/35">
              <Monitor className="h-3.5 w-3.5" /> All eyes this way
            </div>
          </div>

          {/* Rows */}
          <div className="overflow-x-auto no-scrollbar pb-2">
            <motion.div
              initial="hidden"
              animate="show"
              variants={{ show: { transition: { staggerChildren: 0.05, delayChildren: 0.3 } } }}
              className="mx-auto flex w-max min-w-full flex-col items-center gap-2.5 sm:gap-3"
            >
              {tierGroups.map((group) => (
                <Fragment key={group.tier}>
                  <div className="mb-1 mt-3 flex w-full items-center gap-3 first:mt-0">
                    <span className="h-px flex-1 bg-gradient-to-r from-transparent to-white/10" />
                    <span className="text-[11px] font-semibold uppercase tracking-[0.2em] text-white/50">
                      {TIERS[group.tier].label} · {formatINR(seatPrice(basePrice, `${group.rows[0]}1`))}
                    </span>
                    <span className="h-px flex-1 bg-gradient-to-l from-transparent to-white/10" />
                  </div>

                  {group.rows.map((row) => (
                    <motion.div key={row} variants={ROW_VARIANTS} className="flex items-center gap-2 sm:gap-3">
                      <span className="w-4 text-right text-xs font-semibold text-white/35">{row}</span>
                      <div className="flex items-center gap-1.5 sm:gap-2">
                        {Array.from({ length: SEAT_COLUMNS }, (_, i) => i + 1).map((col) => {
                          const id = `${row}${col}`;
                          const isBooked = booked.has(id);
                          const isSelected = selected.includes(id);
                          const tier = tierForRow(row);
                          return (
                            <Fragment key={id}>
                              {AISLE_AFTER.includes(col - 1) && <span className="w-5 sm:w-9" aria-hidden />}
                              <motion.button
                                type="button"
                                onClick={() => toggleSeat(id)}
                                aria-pressed={isSelected}
                                aria-label={`Seat ${id}, ${TIERS[tier].label}, ${isBooked ? "booked" : isSelected ? "selected" : "available"}`}
                                disabled={false}
                                animate={shakeSeat === id ? { x: [0, -3, 3, -3, 3, 0] } : { x: 0 }}
                                transition={{ duration: 0.4 }}
                                whileHover={isBooked ? undefined : { scale: 1.14, y: -1 }}
                                whileTap={isBooked ? undefined : { scale: 0.88 }}
                                className={`relative grid h-7 w-7 place-items-center rounded-t-[10px] rounded-b-[5px] border text-[10px] font-semibold transition-colors duration-200 sm:h-8 sm:w-8 sm:text-[11px] ${
                                  isBooked
                                    ? "cursor-not-allowed border-transparent bg-white/[0.035] text-white/20"
                                    : isSelected
                                      ? "border-transparent bg-gradient-to-br from-[#f7c15c] to-[#ff8a5b] text-[#0a0a0f] shadow-[0_0_20px_rgba(247,193,92,0.65)]"
                                      : TIER_STYLES[tier]
                                }`}
                              >
                                {isBooked ? <X className="h-3 w-3 opacity-60" strokeWidth={2.5} /> : col}
                                {isSelected && (
                                  <motion.span
                                    initial={{ scale: 0, opacity: 0 }}
                                    animate={{ scale: 1, opacity: 1 }}
                                    className="absolute -right-1 -top-1 grid h-3.5 w-3.5 place-items-center rounded-full bg-white text-[#0a0a0f]"
                                  >
                                    <Check className="h-2.5 w-2.5" strokeWidth={3} />
                                  </motion.span>
                                )}
                              </motion.button>
                            </Fragment>
                          );
                        })}
                      </div>
                      <span className="w-4 text-xs font-semibold text-white/35">{row}</span>
                    </motion.div>
                  ))}
                </Fragment>
              ))}
            </motion.div>
          </div>

          {/* Legend */}
          <div className="mt-10 flex flex-wrap items-center justify-center gap-x-6 gap-y-3 border-t border-line pt-6 text-xs text-white/60">
            <LegendItem className="border-white/15 bg-white/[0.04]" label="Available" />
            <LegendItem className="border-transparent bg-gradient-to-br from-[#f7c15c] to-[#ff8a5b]" label="Selected" />
            <LegendItem className="border-transparent bg-white/[0.035]" label="Booked" icon={<X className="h-2.5 w-2.5 text-white/30" />} />
            <LegendItem className="border-violet-300/35 bg-violet-400/10" label="Recliner" />
            <LegendItem className="border-gold/40 bg-gold/10" label="Gold" />
          </div>
        </motion.section>

        {/* Sidebar summary (desktop) */}
        <motion.aside
          initial={{ opacity: 0, x: 24 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.8, delay: 0.15, ease: [0.22, 1, 0.36, 1] }}
          className="lg:sticky lg:top-28 lg:h-fit"
        >
          <div className="glass overflow-hidden rounded-[28px]">
            <div className="flex gap-4 border-b border-line p-5">
              <div className="relative h-24 w-16 shrink-0 overflow-hidden rounded-xl">
                <img src={movie.poster} alt="" className="h-full w-full object-cover" />
              </div>
              <div className="min-w-0">
                <p className="truncate font-display text-lg font-bold">{movie.title}</p>
                <p className="mt-1 text-xs text-muted">
                  {movie.language} · {movie.certificate} · {format}
                </p>
                <p className="mt-3 text-sm font-semibold text-gold">{formatTime(startsAt)}</p>
                <p className="text-xs text-white/50">{longDate(startsAt)}</p>
              </div>
            </div>
            <div className="space-y-3 p-5 text-sm">
              <div className="flex justify-between text-white/60">
                <span>Cinema</span>
                <span className="text-right text-white/90">{theater.name}</span>
              </div>
              <div className="flex justify-between text-white/60">
                <span>Screen</span>
                <span className="text-white/90">{screen}</span>
              </div>
              <div className="flex justify-between text-white/60">
                <span>City</span>
                <span className="text-white/90">{theater.city}</span>
              </div>
            </div>

            <div className="border-t border-line p-5">
              <p className="text-xs font-semibold uppercase tracking-[0.16em] text-white/40">Your seats</p>
              <div className="mt-3 flex min-h-[40px] flex-wrap gap-2">
                <AnimatePresence initial={false}>
                  {selected.length === 0 && (
                    <motion.span
                      key="empty"
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      exit={{ opacity: 0 }}
                      className="text-sm text-white/40"
                    >
                      No seats selected yet
                    </motion.span>
                  )}
                  {sortSeats(selected).map((id) => (
                    <motion.button
                      layout
                      key={id}
                      initial={{ scale: 0.6, opacity: 0 }}
                      animate={{ scale: 1, opacity: 1 }}
                      exit={{ scale: 0.6, opacity: 0 }}
                      onClick={() => toggleSeat(id)}
                      className="group flex items-center gap-1.5 rounded-full bg-gold/15 px-3 py-1 text-xs font-semibold text-gold ring-1 ring-gold/30 transition hover:bg-rose-500/15 hover:text-rose-300 hover:ring-rose-400/30"
                      title="Remove seat"
                    >
                      {id}
                      <X className="h-3 w-3 opacity-60 group-hover:opacity-100" />
                    </motion.button>
                  ))}
                </AnimatePresence>
              </div>

              <div className="mt-5 space-y-2 border-t border-line pt-5 text-sm">
                {(Object.keys(TIERS) as SeatTier[]).map((tier) =>
                  breakdown[tier].count > 0 ? (
                    <motion.div
                      key={tier}
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: "auto" }}
                      className="flex justify-between text-white/60"
                    >
                      <span>
                        {TIERS[tier].label} × {breakdown[tier].count}
                      </span>
                      <span className="text-white/90">{formatINR(breakdown[tier].amount)}</span>
                    </motion.div>
                  ) : null,
                )}
                {seatCount > 0 && (
                  <div className="flex justify-between text-white/60">
                    <span>Convenience fee</span>
                    <span className="text-white/90">{formatINR(CONVENIENCE_FEE * seatCount)}</span>
                  </div>
                )}
                <div className="flex items-center justify-between border-t border-line pt-3">
                  <span className="font-medium">Total</span>
                  <motion.span key={total} initial={{ scale: 1.15, color: "#f7c15c" }} animate={{ scale: 1, color: "#ffffff" }} className="font-display text-2xl font-bold">
                    {formatINR(total)}
                  </motion.span>
                </div>
              </div>

              <button
                type="button"
                disabled={seatCount === 0}
                onClick={() => setReviewOpen(true)}
                className="btn-gold mt-5 flex w-full items-center justify-center gap-2 rounded-full py-3.5 text-sm"
              >
                Continue to pay <ArrowRight className="h-4 w-4" />
              </button>
              <p className="mt-3 flex items-center justify-center gap-1.5 text-[11px] text-white/35">
                <ShieldCheck className="h-3.5 w-3.5" /> Secure checkout · Max {MAX_SEATS_PER_BOOKING} seats
              </p>
            </div>
          </div>
        </motion.aside>
      </div>

      {/* Mobile sticky bar */}
      <AnimatePresence>
        {seatCount > 0 && !reviewOpen && (
          <motion.div
            initial={{ y: 120, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            exit={{ y: 120, opacity: 0 }}
            transition={{ type: "spring", stiffness: 320, damping: 30 }}
            className="fixed inset-x-3 bottom-4 z-40 lg:hidden"
          >
            <div className="glass flex items-center justify-between gap-4 rounded-2xl p-4 shadow-[0_20px_60px_-15px_rgba(0,0,0,0.9)]">
              <div>
                <p className="text-xs text-white/50">
                  {seatCount} seat{seatCount > 1 ? "s" : ""} · {sortSeats(selected).join(", ")}
                </p>
                <p className="font-display text-xl font-bold">{formatINR(total)}</p>
              </div>
              <button onClick={() => setReviewOpen(true)} className="btn-gold rounded-full px-5 py-3 text-sm">
                Pay now
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Notice toast */}
      <AnimatePresence>
        {notice && (
          <motion.div
            initial={{ opacity: 0, y: -12, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -12, scale: 0.96 }}
            className="fixed left-1/2 top-24 z-[70] flex -translate-x-1/2 items-center gap-2 rounded-full border border-rose-400/30 bg-rose-500/15 px-5 py-2.5 text-sm text-rose-100 backdrop-blur-xl"
          >
            <AlertCircle className="h-4 w-4" /> {notice}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Review / payment modal */}
      <AnimatePresence>
        {reviewOpen && (
          <motion.div
            className="fixed inset-0 z-[60] grid place-items-center p-4"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
          >
            <motion.div
              className="absolute inset-0 bg-black/70 backdrop-blur-md"
              onClick={() => status !== "paying" && closeReview()}
            />
            <motion.div
              role="dialog"
              aria-modal="true"
              initial={{ opacity: 0, y: 40, scale: 0.94 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 30, scale: 0.96 }}
              transition={{ type: "spring", stiffness: 300, damping: 28 }}
              className="relative w-full max-w-md overflow-hidden rounded-[28px] border border-white/10 bg-surface-2 shadow-[0_40px_120px_-20px_rgba(0,0,0,0.95)]"
            >
              <div className="absolute -right-16 -top-16 h-48 w-48 rounded-full bg-gradient-to-br from-[#f7c15c]/30 to-[#ff8a5b]/0 blur-3xl" aria-hidden />

              <AnimatePresence mode="wait">
                {status !== "done" ? (
                  <motion.div
                    key="review"
                    initial={{ opacity: 0, x: 20 }}
                    animate={{ opacity: 1, x: 0 }}
                    exit={{ opacity: 0, x: -20 }}
                    className="relative p-7"
                  >
                    <div className="flex items-start justify-between">
                      <div>
                        <p className="text-xs font-semibold uppercase tracking-[0.2em] text-gold">Review booking</p>
                        <h3 className="mt-1 font-display text-2xl font-bold">{movie.title}</h3>
                        <p className="mt-1 text-sm text-muted">
                          {theater.name} · {formatTime(startsAt)}
                        </p>
                      </div>
                      <button
                        onClick={closeReview}
                        disabled={status === "paying"}
                        className="grid h-9 w-9 place-items-center rounded-full border border-line text-white/60 transition hover:text-white disabled:opacity-40"
                        aria-label="Close"
                      >
                        <X className="h-4 w-4" />
                      </button>
                    </div>

                    <div className="mt-6 rounded-2xl border border-line bg-white/[0.03] p-4">
                      <div className="flex items-center justify-between text-sm">
                        <span className="text-white/60">Seats</span>
                        <span className="font-semibold text-gold">{sortSeats(selected).join(", ")}</span>
                      </div>
                      <div className="mt-3 space-y-2 border-t border-line pt-3 text-sm">
                        {(Object.keys(TIERS) as SeatTier[]).map((tier) =>
                          breakdown[tier].count > 0 ? (
                            <div key={tier} className="flex justify-between text-white/65">
                              <span>
                                {TIERS[tier].label} × {breakdown[tier].count}
                              </span>
                              <span>{formatINR(breakdown[tier].amount)}</span>
                            </div>
                          ) : null,
                        )}
                        <div className="flex justify-between text-white/65">
                          <span>Convenience fee</span>
                          <span>{formatINR(CONVENIENCE_FEE * seatCount)}</span>
                        </div>
                      </div>
                      <div className="mt-3 flex justify-between border-t border-line pt-3">
                        <span className="font-medium">Total payable</span>
                        <span className="font-display text-xl font-bold">{formatINR(total)}</span>
                      </div>
                    </div>

                    {errorMsg && (
                      <motion.p
                        initial={{ opacity: 0, y: -6 }}
                        animate={{ opacity: 1, y: 0 }}
                        className="mt-4 flex items-start gap-2 rounded-xl border border-rose-400/30 bg-rose-500/10 p-3 text-sm text-rose-200"
                      >
                        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" /> {errorMsg}
                      </motion.p>
                    )}

                    <motion.button
                      whileTap={{ scale: 0.97 }}
                      onClick={handlePay}
                      disabled={status === "paying" || seatCount === 0}
                      className="btn-gold mt-6 flex w-full items-center justify-center gap-2 rounded-full py-4 text-sm"
                    >
                      {status === "paying" ? (
                        <>
                          <Loader2 className="h-4 w-4 animate-spin" /> Processing payment…
                        </>
                      ) : (
                        <>Pay {formatINR(total)} securely</>
                      )}
                    </motion.button>
                    <p className="mt-3 text-center text-[11px] text-white/35">
                      Demo checkout — no real payment is charged.
                    </p>
                  </motion.div>
                ) : (
                  <motion.div
                    key="success"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    className="relative p-8 text-center"
                  >
                    <motion.div
                      initial={{ scale: 0 }}
                      animate={{ scale: 1 }}
                      transition={{ type: "spring", stiffness: 260, damping: 16, delay: 0.1 }}
                      className="mx-auto grid h-20 w-20 place-items-center rounded-full bg-gradient-to-br from-[#f7c15c] to-[#ff8a5b] shadow-[0_0_50px_rgba(247,193,92,0.6)]"
                    >
                      <svg viewBox="0 0 24 24" className="h-10 w-10 text-[#0a0a0f]" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
                        <motion.path
                          d="M5 13l4 4L19 7"
                          initial={{ pathLength: 0 }}
                          animate={{ pathLength: 1 }}
                          transition={{ duration: 0.6, delay: 0.4 }}
                        />
                      </svg>
                    </motion.div>
                    <motion.h3
                      initial={{ opacity: 0, y: 10 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ delay: 0.5 }}
                      className="mt-6 font-display text-3xl font-bold"
                    >
                      Booking confirmed!
                    </motion.h3>
                    <motion.p
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      transition={{ delay: 0.6 }}
                      className="mt-2 text-sm text-muted"
                    >
                      Enjoy {movie.title} at {theater.name}. Seats {sortSeats(selected).join(", ")}.
                    </motion.p>
                    <motion.div
                      initial={{ opacity: 0, scale: 0.9 }}
                      animate={{ opacity: 1, scale: 1 }}
                      transition={{ delay: 0.7 }}
                      className="mx-auto mt-6 inline-flex items-center gap-3 rounded-2xl border border-dashed border-gold/40 bg-gold/5 px-6 py-3"
                    >
                      <Ticket className="h-4 w-4 text-gold" />
                      <span className="font-mono text-lg font-semibold tracking-[0.25em] text-gold">{bookingCode}</span>
                    </motion.div>
                    <motion.div
                      initial={{ opacity: 0, y: 10 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ delay: 0.85 }}
                      className="mt-8 flex flex-col gap-3 sm:flex-row"
                    >
                      <button
                        onClick={() => router.push("/bookings")}
                        className="btn-gold flex-1 rounded-full py-3.5 text-sm"
                      >
                        View my tickets
                      </button>
                      <button
                        onClick={() => router.push("/")}
                        className="flex-1 rounded-full border border-line py-3.5 text-sm font-medium transition hover:bg-white/5"
                      >
                        Keep browsing
                      </button>
                    </motion.div>
                  </motion.div>
                )}
              </AnimatePresence>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

function sortSeats(ids: string[]) {
  return [...ids].sort((a, b) =>
    a.charAt(0) === b.charAt(0) ? Number(a.slice(1)) - Number(b.slice(1)) : a.localeCompare(b),
  );
}

function LegendItem({ className, label, icon }: { className: string; label: string; icon?: ReactNode }) {
  return (
    <span className="flex items-center gap-2">
      <span className={`grid h-5 w-5 place-items-center rounded-t-md rounded-b-[4px] border ${className}`}>{icon}</span>
      {label}
    </span>
  );
}
