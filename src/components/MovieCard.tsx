"use client";

import Link from "next/link";
import Image from "next/image";
import { useState, type MouseEvent } from "react";
import { motion, useMotionValue, useSpring, useTransform } from "motion/react";
import { ArrowUpRight, Star } from "lucide-react";
import type { movies } from "@/db/schema";
import { formatDuration, longDate } from "@/lib/format";

export type MovieItem = typeof movies.$inferSelect;

export function MovieCard({ movie, index = 0, showDate = false }: { movie: MovieItem; index?: number; showDate?: boolean }) {
  const [imgError, setImgError] = useState(false);
  const isComing = movie.status === "coming";

  const rotateX = useMotionValue(0);
  const rotateY = useMotionValue(0);
  const sRotateX = useSpring(rotateX, { stiffness: 180, damping: 18 });
  const sRotateY = useSpring(rotateY, { stiffness: 180, damping: 18 });
  const glareX = useTransform(sRotateY, [-8, 8], ["0%", "100%"]);

  function handleMove(e: MouseEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width;
    const py = (e.clientY - rect.top) / rect.height;
    rotateY.set((px - 0.5) * 12);
    rotateX.set((0.5 - py) * 10);
  }

  function handleLeave() {
    rotateX.set(0);
    rotateY.set(0);
  }

  return (
    <motion.div
      layout
      initial={{ opacity: 0, y: 40 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, scale: 0.92 }}
      transition={{ duration: 0.6, delay: Math.min(index * 0.06, 0.4), ease: [0.22, 1, 0.36, 1] }}
      className="group"
    >
      <Link href={`/movies/${movie.slug}`} className="block">
        <motion.div
          onMouseMove={handleMove}
          onMouseLeave={handleLeave}
          style={{ rotateX: sRotateX, rotateY: sRotateY, transformPerspective: 900 }}
          className="relative aspect-[2/3] overflow-hidden rounded-2xl border border-line bg-surface shadow-[0_20px_50px_-25px_rgba(0,0,0,0.9)] transition-shadow duration-500 group-hover:shadow-[0_30px_70px_-25px_rgba(247,193,92,0.35)]"
        >
          {!imgError ? (
            <Image
              src={movie.posterUrl}
              alt={`${movie.title} poster`}
              fill
              sizes="(max-width: 640px) 50vw, (max-width: 1024px) 33vw, 22vw"
              className="object-cover transition-transform duration-700 ease-out group-hover:scale-110"
              onError={() => setImgError(true)}
            />
          ) : (
            <div
              className="absolute inset-0 grid place-items-center p-6 text-center"
              style={{ background: `linear-gradient(160deg, ${movie.accent}, #0b0b12 80%)` }}
            >
              <span className="font-display text-3xl font-bold leading-tight">{movie.title}</span>
            </div>
          )}

          <motion.div
            aria-hidden
            style={{ left: glareX }}
            className="pointer-events-none absolute inset-y-0 -left-1/2 w-1/2 bg-gradient-to-r from-transparent via-white/15 to-transparent opacity-0 transition-opacity duration-500 group-hover:opacity-100"
          />

          <div className="absolute inset-x-0 top-0 flex items-start justify-between p-3">
            <span className="glass flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold">
              <Star className="h-3 w-3 fill-[#f7c15c] text-[#f7c15c]" />
              {(movie.rating / 10).toFixed(1)}
            </span>
            <span className="glass rounded-full px-2 py-1 text-[10px] font-semibold tracking-wider text-white/80">
              {movie.certificate}
            </span>
          </div>

          <div className="absolute inset-x-0 bottom-0 translate-y-full bg-gradient-to-t from-black via-black/80 to-transparent p-4 pt-14 transition-transform duration-500 ease-out group-hover:translate-y-0">
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold text-white">
                {isComing ? "View details" : "Book tickets"}
              </span>
              <span className="grid h-8 w-8 place-items-center rounded-full bg-gradient-to-br from-[#f7c15c] to-[#ff8a5b] text-[#0a0a0f]">
                <ArrowUpRight className="h-4 w-4" />
              </span>
            </div>
          </div>
        </motion.div>

        <div className="mt-4 px-1">
          <h3 className="line-clamp-1 font-display text-lg font-semibold leading-tight text-white transition-colors group-hover:text-gold">
            {movie.title}
          </h3>
          <p className="mt-1 line-clamp-1 text-xs text-muted">
            {movie.language} · {movie.genres}
          </p>
          <p className="mt-1 text-xs text-white/40">
            {showDate && isComing
              ? `Releases ${longDate(new Date(movie.releaseDate))}`
              : formatDuration(movie.durationMins)}
          </p>
        </div>
      </Link>
    </motion.div>
  );
}
