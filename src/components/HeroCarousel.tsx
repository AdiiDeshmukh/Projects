"use client";

import Link from "next/link";
import Image from "next/image";
import { useEffect, useState, type MouseEvent } from "react";
import { AnimatePresence, motion, useMotionValue, useSpring, useTransform } from "motion/react";
import { ArrowRight, Clock, Play, Star } from "lucide-react";
import type { MovieItem } from "./MovieCard";
import { formatDuration } from "@/lib/format";

const SLIDE_MS = 6500;

export function HeroCarousel({ movies }: { movies: MovieItem[] }) {
  const [index, setIndex] = useState(0);
  const [paused, setPaused] = useState(false);

  useEffect(() => {
    if (movies.length < 2 || paused) return;
    const id = setInterval(() => setIndex((i) => (i + 1) % movies.length), SLIDE_MS);
    return () => clearInterval(id);
  }, [movies.length, paused]);

  // Parallax on the poster
  const mx = useMotionValue(0);
  const my = useMotionValue(0);
  const sx = useSpring(mx, { stiffness: 120, damping: 20 });
  const sy = useSpring(my, { stiffness: 120, damping: 20 });
  const bgX = useTransform(sx, [-0.5, 0.5], [-14, 14]);
  const bgY = useTransform(sy, [-0.5, 0.5], [-10, 10]);

  function handleMove(e: MouseEvent<HTMLElement>) {
    const r = e.currentTarget.getBoundingClientRect();
    mx.set((e.clientX - r.left) / r.width - 0.5);
    my.set((e.clientY - r.top) / r.height - 0.5);
  }

  if (movies.length === 0) return null;
  const movie = movies[index];

  return (
    <section
      onMouseMove={handleMove}
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => {
        setPaused(false);
        mx.set(0);
        my.set(0);
      }}
      className="relative isolate overflow-hidden"
    >
      {/* Cinematic background */}
      <div className="absolute inset-0 -z-10">
        <Image
          src="/images/hero.jpg"
          alt=""
          fill
          priority
          sizes="100vw"
          className="object-cover opacity-40 animate-kenburns"
        />
        <div className="absolute inset-0 bg-gradient-to-r from-ink via-ink/85 to-ink/40" />
        <div className="absolute inset-0 bg-gradient-to-t from-ink via-transparent to-ink/60" />
        <AnimatePresence mode="wait">
          <motion.div
            key={`glow-${movie.id}`}
            initial={{ opacity: 0 }}
            animate={{ opacity: 0.35 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 1.2 }}
            className="absolute -right-40 top-10 h-[520px] w-[520px] rounded-full blur-[120px]"
            style={{ background: movie.accent }}
          />
        </AnimatePresence>
      </div>

      <div className="mx-auto grid max-w-7xl items-center gap-10 px-6 pb-16 pt-36 md:min-h-[88vh] md:grid-cols-[1.25fr_1fr] md:pb-24">
        <div className="relative z-10">
          <AnimatePresence mode="wait">
            <motion.div
              key={movie.id}
              initial="hidden"
              animate="show"
              exit="exit"
              variants={{
                hidden: {},
                show: { transition: { staggerChildren: 0.08 } },
                exit: { opacity: 0, y: -16, transition: { duration: 0.35 } },
              }}
            >
              <motion.div
                variants={{ hidden: { opacity: 0, y: 16 }, show: { opacity: 1, y: 0 } }}
                className="flex flex-wrap items-center gap-2"
              >
                <span className="glass rounded-full px-3 py-1 text-xs font-medium text-white/80">
                  {movie.language}
                </span>
                <span className="glass flex items-center gap-1 rounded-full px-3 py-1 text-xs font-medium text-white/80">
                  <Star className="h-3 w-3 fill-[#f7c15c] text-[#f7c15c]" /> {(movie.rating / 10).toFixed(1)} / 10
                </span>
                <span className="glass rounded-full px-3 py-1 text-xs font-medium text-white/80">{movie.certificate}</span>
              </motion.div>

              <motion.h1
                variants={{ hidden: { opacity: 0, y: 30 }, show: { opacity: 1, y: 0 } }}
                transition={{ duration: 0.9, ease: [0.22, 1, 0.36, 1] }}
                className="mt-6 font-display text-[clamp(2.8rem,7vw,5.5rem)] font-extrabold leading-[0.95] tracking-tight"
              >
                {movie.title}
              </motion.h1>

              <motion.p
                variants={{ hidden: { opacity: 0, y: 16 }, show: { opacity: 1, y: 0 } }}
                className="mt-5 max-w-xl font-display text-xl text-gold-gradient md:text-2xl"
              >
                {movie.tagline}
              </motion.p>

              <motion.p
                variants={{ hidden: { opacity: 0, y: 16 }, show: { opacity: 1, y: 0 } }}
                className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-2 text-sm text-white/60"
              >
                <span className="flex items-center gap-1.5"><Clock className="h-4 w-4" /> {formatDuration(movie.durationMins)}</span>
                <span>{movie.genres}</span>
                <span>Dir. {movie.director}</span>
              </motion.p>

              <motion.div
                variants={{ hidden: { opacity: 0, y: 16 }, show: { opacity: 1, y: 0 } }}
                className="mt-8 flex flex-wrap items-center gap-3"
              >
                <Link
                  href={`/movies/${movie.slug}`}
                  className="btn-gold group inline-flex items-center gap-2 rounded-full px-7 py-3.5 text-sm"
                >
                  {movie.status === "now" ? "Book tickets" : "View details"}
                  <ArrowRight className="h-4 w-4 transition-transform duration-300 group-hover:translate-x-1" />
                </Link>
                <Link
                  href={`/movies/${movie.slug}`}
                  className="glass inline-flex items-center gap-2 rounded-full px-6 py-3.5 text-sm font-medium transition hover:bg-white/10"
                >
                  <Play className="h-4 w-4 fill-white" /> Details
                </Link>
              </motion.div>
            </motion.div>
          </AnimatePresence>

          {/* Slide selector */}
          <div className="mt-12 flex items-center gap-3">
            {movies.map((m, i) => (
              <button
                key={m.id}
                onClick={() => setIndex(i)}
                aria-label={`Show ${m.title}`}
                className="group relative h-1 w-16 overflow-hidden rounded-full bg-white/15 transition-all hover:bg-white/30 sm:w-24"
              >
                {i === index && (
                  <motion.span
                    key={`progress-${index}`}
                    initial={{ width: "0%" }}
                    animate={{ width: paused ? undefined : "100%" }}
                    transition={{ duration: SLIDE_MS / 1000, ease: "linear" }}
                    className="absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-[#f7c15c] to-[#ff8a5b]"
                  />
                )}
                {i < index && <span className="absolute inset-0 bg-white/60" />}
              </button>
            ))}
          </div>
        </div>

        {/* Poster */}
        <div className="relative z-10 mx-auto hidden w-full max-w-[380px] md:block">
          <AnimatePresence mode="wait">
            <motion.div
              key={`poster-${movie.id}`}
              initial={{ opacity: 0, scale: 0.9, rotate: -4, x: 40 }}
              animate={{ opacity: 1, scale: 1, rotate: 0, x: 0 }}
              exit={{ opacity: 0, scale: 0.94, rotate: 3, x: -30 }}
              transition={{ duration: 0.8, ease: [0.22, 1, 0.36, 1] }}
              style={{ x: bgX, y: bgY }}
            >
              <div className="animate-float relative aspect-[2/3] overflow-hidden rounded-[28px] border border-white/10 shadow-[0_40px_120px_-30px_rgba(0,0,0,0.9)]">
                <Image
                  src={movie.posterUrl}
                  alt={`${movie.title} poster`}
                  fill
                  priority
                  sizes="380px"
                  className="object-cover"
                />
                <div className="absolute inset-0 bg-gradient-to-t from-black/50 via-transparent to-white/5" />
              </div>
              <div
                className="absolute -inset-6 -z-10 rounded-[40px] opacity-40 blur-3xl"
                style={{ background: `radial-gradient(circle, ${movie.accent}, transparent 70%)` }}
              />
            </motion.div>
          </AnimatePresence>
        </div>
      </div>
    </section>
  );
}
