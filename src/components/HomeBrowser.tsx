"use client";

import { useMemo, useState } from "react";
import { AnimatePresence, LayoutGroup, motion } from "motion/react";
import { Search, X, SlidersHorizontal, CalendarClock } from "lucide-react";
import { MovieCard, type MovieItem } from "./MovieCard";
import { Reveal } from "./Reveal";

export function HomeBrowser({ nowMovies, comingMovies }: { nowMovies: MovieItem[]; comingMovies: MovieItem[] }) {
  const [query, setQuery] = useState("");
  const [language, setLanguage] = useState("All");

  const languages = useMemo(
    () => ["All", ...Array.from(new Set(nowMovies.map((m) => m.language)))],
    [nowMovies],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return nowMovies.filter((m) => {
      const matchesLang = language === "All" || m.language === language;
      const matchesQuery =
        !q ||
        m.title.toLowerCase().includes(q) ||
        m.genres.toLowerCase().includes(q) ||
        m.director.toLowerCase().includes(q) ||
        m.cast.toLowerCase().includes(q);
      return matchesLang && matchesQuery;
    });
  }, [nowMovies, query, language]);

  return (
    <>
      {/* Now showing */}
      <section id="now-showing" className="mx-auto max-w-7xl scroll-mt-28 px-6 py-20">
        <Reveal>
          <div className="flex flex-col gap-6 md:flex-row md:items-end md:justify-between">
            <div>
              <p className="text-xs font-semibold uppercase tracking-[0.22em] text-gold">Book your seat</p>
              <h2 className="mt-2 font-display text-3xl font-bold tracking-tight md:text-4xl">Now Showing</h2>
              <p className="mt-2 text-sm text-muted">Latest blockbusters playing in cinemas near you.</p>
            </div>

            <div className="relative w-full md:w-80">
              <Search className="pointer-events-none absolute left-4 top-1/2 h-4 w-4 -translate-y-1/2 text-white/40" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search movies, genres, cast…"
                className="w-full rounded-full border border-line bg-white/[0.03] py-3 pl-11 pr-10 text-sm text-white placeholder:text-white/35 outline-none transition focus:border-gold/50 focus:bg-white/[0.06] focus:ring-4 focus:ring-gold/10"
              />
              <AnimatePresence>
                {query && (
                  <motion.button
                    initial={{ opacity: 0, scale: 0.6 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: 0.6 }}
                    onClick={() => setQuery("")}
                    className="absolute right-3 top-1/2 grid h-6 w-6 -translate-y-1/2 place-items-center rounded-full bg-white/10 text-white/70 hover:bg-white/20"
                    aria-label="Clear search"
                  >
                    <X className="h-3.5 w-3.5" />
                  </motion.button>
                )}
              </AnimatePresence>
            </div>
          </div>
        </Reveal>

        <Reveal delay={0.1}>
          <div className="mt-8 flex items-center gap-2 overflow-x-auto no-scrollbar">
            <span className="mr-1 hidden items-center gap-1.5 text-xs font-medium text-white/50 sm:flex">
              <SlidersHorizontal className="h-3.5 w-3.5" /> Language
            </span>
            <LayoutGroup id="lang">
              {languages.map((lang) => {
                const active = lang === language;
                return (
                  <button
                    key={lang}
                    onClick={() => setLanguage(lang)}
                    className={`relative shrink-0 rounded-full px-4 py-2 text-sm font-medium transition-colors ${
                      active ? "text-[#0a0a0f]" : "text-white/70 hover:text-white"
                    }`}
                  >
                    {active && (
                      <motion.span
                        layoutId="lang-pill"
                        className="absolute inset-0 rounded-full bg-gradient-to-r from-[#f7c15c] to-[#ff8a5b]"
                        transition={{ type: "spring", stiffness: 380, damping: 30 }}
                      />
                    )}
                    <span className="relative">{lang}</span>
                  </button>
                );
              })}
            </LayoutGroup>
          </div>
        </Reveal>

        <motion.div
          layout
          className="mt-10 grid grid-cols-2 gap-x-5 gap-y-10 md:grid-cols-3 lg:grid-cols-3 xl:grid-cols-6"
        >
          <AnimatePresence mode="popLayout">
            {filtered.map((movie, i) => (
              <MovieCard key={movie.id} movie={movie} index={i} />
            ))}
          </AnimatePresence>
        </motion.div>

        {filtered.length === 0 && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            className="glass mt-12 rounded-3xl p-12 text-center"
          >
            <p className="font-display text-xl font-semibold">No movies match your search</p>
            <p className="mt-2 text-sm text-muted">Try another title, genre or language.</p>
          </motion.div>
        )}
      </section>

      {/* Coming soon */}
      {comingMovies.length > 0 && (
        <section id="coming-soon" className="scroll-mt-28 border-t border-line py-20">
          <div className="mx-auto max-w-7xl px-6">
            <Reveal>
              <div className="flex items-end justify-between gap-6">
                <div>
                  <p className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.22em] text-gold">
                    <CalendarClock className="h-3.5 w-3.5" /> Get ready
                  </p>
                  <h2 className="mt-2 font-display text-3xl font-bold tracking-tight md:text-4xl">Coming Soon</h2>
                </div>
              </div>
            </Reveal>
          </div>
          <div className="mt-10 flex gap-6 overflow-x-auto px-6 pb-6 no-scrollbar snap-x snap-mandatory md:px-[max(1.5rem,calc((100vw-80rem)/2+1.5rem))]">
            {comingMovies.map((movie, i) => (
              <div key={movie.id} className="w-56 shrink-0 snap-start sm:w-64">
                <MovieCard movie={movie} index={i} showDate />
              </div>
            ))}
          </div>
        </section>
      )}
    </>
  );
}
