"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Bell, BellRing, Clock, MapPin } from "lucide-react";
import { dateKey, dayLabel, formatINR, formatTime, longDate } from "@/lib/format";

export type ShowtimeItem = {
  id: number;
  startsAt: Date;
  screen: string;
  format: string;
  basePrice: number;
  theaterId: number;
  theaterName: string;
  theaterCity: string;
  theaterAddress: string;
  amenities: string;
};

export function RatingRing({ score }: { score: number }) {
  const radius = 34;
  const circumference = 2 * Math.PI * radius;
  const pct = score / 100;
  return (
    <div className="relative grid h-24 w-24 place-items-center">
      <svg viewBox="0 0 80 80" className="h-24 w-24 -rotate-90">
        <circle cx="40" cy="40" r={radius} stroke="rgba(255,255,255,0.08)" strokeWidth="6" fill="none" />
        <motion.circle
          cx="40"
          cy="40"
          r={radius}
          stroke="url(#ringGrad)"
          strokeWidth="6"
          strokeLinecap="round"
          fill="none"
          strokeDasharray={circumference}
          initial={{ strokeDashoffset: circumference }}
          animate={{ strokeDashoffset: circumference * (1 - pct) }}
          transition={{ duration: 1.4, ease: [0.22, 1, 0.36, 1], delay: 0.3 }}
        />
        <defs>
          <linearGradient id="ringGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#f7c15c" />
            <stop offset="100%" stopColor="#ff8a5b" />
          </linearGradient>
        </defs>
      </svg>
      <div className="absolute text-center">
        <p className="font-display text-2xl font-bold leading-none">{(score / 10).toFixed(1)}</p>
        <p className="mt-0.5 text-[10px] uppercase tracking-wider text-white/50">Rating</p>
      </div>
    </div>
  );
}

export function ShowtimePicker({
  showtimes,
  isComing,
  releaseDate,
  movieTitle,
}: {
  showtimes: ShowtimeItem[];
  isComing: boolean;
  releaseDate: Date;
  movieTitle: string;
}) {
  const days = useMemo(() => {
    const seen = new Map<string, Date>();
    for (const s of showtimes) {
      const key = dateKey(s.startsAt);
      if (!seen.has(key)) seen.set(key, s.startsAt);
    }
    return Array.from(seen.entries()).map(([key, date]) => ({ key, date }));
  }, [showtimes]);

  const [activeDay, setActiveDay] = useState<string | null>(null);
  const [reminded, setReminded] = useState(false);
  const currentDay = activeDay ?? days[0]?.key ?? null;

  const dayShows = useMemo(() => {
    const list = showtimes.filter((s) => dateKey(s.startsAt) === currentDay);
    const byTheater = new Map<number, { name: string; city: string; address: string; amenities: string; shows: ShowtimeItem[] }>();
    for (const s of list) {
      if (!byTheater.has(s.theaterId)) {
        byTheater.set(s.theaterId, {
          name: s.theaterName,
          city: s.theaterCity,
          address: s.theaterAddress,
          amenities: s.amenities,
          shows: [],
        });
      }
      byTheater.get(s.theaterId)!.shows.push(s);
    }
    return Array.from(byTheater.values());
  }, [showtimes, currentDay]);

  if (isComing) {
    return (
      <div className="glass flex flex-col items-start gap-5 rounded-3xl p-8 md:flex-row md:items-center md:justify-between">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-gold">Coming soon</p>
          <h3 className="mt-2 font-display text-2xl font-bold">Releasing {longDate(releaseDate)}</h3>
          <p className="mt-2 text-sm text-muted">Showtimes for {movieTitle} will open closer to the release.</p>
        </div>
        <motion.button
          whileTap={{ scale: 0.96 }}
          onClick={() => setReminded((v) => !v)}
          className={`flex items-center gap-2 rounded-full px-6 py-3 text-sm font-semibold transition ${
            reminded ? "border border-gold/40 bg-gold/10 text-gold" : "btn-gold"
          }`}
        >
          {reminded ? <BellRing className="h-4 w-4" /> : <Bell className="h-4 w-4" />}
          {reminded ? "Reminder set" : "Notify me"}
        </motion.button>
      </div>
    );
  }

  if (days.length === 0) {
    return (
      <div className="glass rounded-3xl p-10 text-center">
        <p className="font-display text-xl font-semibold">No shows scheduled right now</p>
        <p className="mt-2 text-sm text-muted">Please check back soon.</p>
      </div>
    );
  }

  return (
    <div>
      {/* Day tabs */}
      <div className="flex gap-2 overflow-x-auto pb-2 no-scrollbar">
        {days.map((d) => {
          const active = d.key === currentDay;
          const label = dayLabel(d.date);
          return (
            <button
              key={d.key}
              onClick={() => setActiveDay(d.key)}
              className={`relative flex min-w-[78px] shrink-0 flex-col items-center rounded-2xl px-4 py-3 transition-colors ${
                active ? "text-[#0a0a0f]" : "border border-line text-white/70 hover:border-white/25 hover:text-white"
              }`}
            >
              {active && (
                <motion.span
                  layoutId="day-pill"
                  className="absolute inset-0 rounded-2xl bg-gradient-to-br from-[#f7c15c] to-[#ff8a5b] shadow-[0_12px_30px_-10px_rgba(247,193,92,0.7)]"
                  transition={{ type: "spring", stiffness: 380, damping: 30 }}
                />
              )}
              <span className="relative text-[11px] font-semibold uppercase tracking-wider opacity-80">{label.weekday}</span>
              <span className="relative font-display text-2xl font-bold leading-none">{label.day}</span>
              <span className="relative text-[11px] opacity-70">{label.month}</span>
            </button>
          );
        })}
      </div>

      {/* Theaters */}
      <AnimatePresence mode="wait">
        <motion.div
          key={currentDay}
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -10 }}
          transition={{ duration: 0.35 }}
          className="mt-6 space-y-4"
        >
          {dayShows.length === 0 && (
            <p className="glass rounded-2xl p-6 text-sm text-muted">No shows on this day.</p>
          )}
          {dayShows.map((theater, ti) => (
            <motion.div
              key={theater.name}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: ti * 0.08, duration: 0.45 }}
              className="rounded-3xl border border-line bg-surface p-6 transition hover:border-white/15"
            >
              <div className="flex flex-col gap-2 md:flex-row md:items-start md:justify-between">
                <div>
                  <h4 className="font-display text-lg font-semibold">{theater.name}</h4>
                  <p className="mt-1 flex items-center gap-1.5 text-sm text-muted">
                    <MapPin className="h-3.5 w-3.5" /> {theater.address}, {theater.city}
                  </p>
                </div>
                <p className="text-xs text-white/40">{theater.amenities}</p>
              </div>

              <div className="mt-5 flex flex-wrap gap-3">
                {theater.shows.map((show, si) => (
                  <motion.div
                    key={show.id}
                    initial={{ opacity: 0, scale: 0.9 }}
                    animate={{ opacity: 1, scale: 1 }}
                    transition={{ delay: ti * 0.08 + si * 0.04, duration: 0.3 }}
                  >
                    <Link
                      href={`/book/${show.id}`}
                      className="group relative flex min-w-[124px] flex-col items-start rounded-2xl border border-gold/25 bg-gold/[0.04] px-4 py-3 transition duration-300 hover:-translate-y-0.5 hover:border-gold hover:bg-gold/15 hover:shadow-[0_12px_30px_-12px_rgba(247,193,92,0.6)]"
                    >
                      <span className="flex items-center gap-1.5 font-display text-lg font-semibold text-white">
                        <Clock className="h-3.5 w-3.5 text-gold" /> {formatTime(show.startsAt)}
                      </span>
                      <span className="mt-1 text-[11px] uppercase tracking-wider text-white/50">
                        {show.format} · {show.screen}
                      </span>
                      <span className="mt-1.5 text-xs font-medium text-gold">From {formatINR(show.basePrice)}</span>
                    </Link>
                  </motion.div>
                ))}
              </div>
            </motion.div>
          ))}
        </motion.div>
      </AnimatePresence>
    </div>
  );
}
