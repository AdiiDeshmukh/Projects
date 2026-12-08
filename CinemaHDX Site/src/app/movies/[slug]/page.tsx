import Image from "next/image";
import Link from "next/link";
import { notFound } from "next/navigation";
import { ArrowLeft, CalendarDays, Clock, Clapperboard, Users } from "lucide-react";
import { getMovieBySlug, getShowtimesForMovie } from "@/lib/queries";
import { formatDuration, longDate } from "@/lib/format";
import { Reveal } from "@/components/Reveal";
import { RatingRing, ShowtimePicker } from "@/components/ShowtimePicker";

export const dynamic = "force-dynamic";

type Props = { params: Promise<{ slug: string }> };

export async function generateMetadata({ params }: Props) {
  const { slug } = await params;
  const movie = await getMovieBySlug(slug);
  return { title: movie ? movie.title : "Movie not found" };
}

export default async function MovieDetailPage({ params }: Props) {
  const { slug } = await params;
  const movie = await getMovieBySlug(slug);
  if (!movie) notFound();

  const showtimes = movie.status === "now" ? await getShowtimesForMovie(movie.id) : [];
  const castList = movie.cast.split(",").map((c) => c.trim());

  return (
    <main className="relative isolate">
      {/* Backdrop */}
      <div className="absolute inset-x-0 top-0 -z-10 h-[620px] overflow-hidden">
        <Image src={movie.posterUrl} alt="" fill sizes="100vw" className="scale-125 object-cover opacity-25 blur-3xl" />
        <div className="absolute inset-0 bg-gradient-to-b from-ink/30 via-ink/80 to-ink" />
        <div
          className="absolute -top-40 left-1/2 h-[500px] w-[700px] -translate-x-1/2 rounded-full opacity-20 blur-[140px]"
          style={{ background: movie.accent }}
        />
      </div>

      <div className="mx-auto max-w-7xl px-6 pb-24 pt-32">
        <Link
          href="/#now-showing"
          className="group inline-flex items-center gap-2 text-sm text-white/60 transition hover:text-white"
        >
          <ArrowLeft className="h-4 w-4 transition-transform group-hover:-translate-x-1" /> Back to movies
        </Link>

        <div className="mt-8 grid gap-12 lg:grid-cols-[360px_1fr]">
          {/* Poster */}
          <Reveal y={0}>
            <div className="relative mx-auto w-full max-w-[360px]">
              <div className="relative aspect-[2/3] overflow-hidden rounded-[28px] border border-white/10 shadow-[0_40px_100px_-30px_rgba(0,0,0,0.9)]">
                <Image src={movie.posterUrl} alt={`${movie.title} poster`} fill priority sizes="360px" className="object-cover" />
              </div>
              <div
                className="absolute -inset-4 -z-10 rounded-[40px] opacity-30 blur-3xl"
                style={{ background: `radial-gradient(circle, ${movie.accent}, transparent 70%)` }}
              />
            </div>
          </Reveal>

          {/* Info */}
          <div>
            <Reveal>
              <div className="flex flex-wrap items-center gap-2">
                <span className="glass rounded-full px-3 py-1 text-xs font-medium text-white/80">{movie.language}</span>
                <span className="glass rounded-full px-3 py-1 text-xs font-medium text-white/80">{movie.certificate}</span>
                <span
                  className={`rounded-full px-3 py-1 text-xs font-semibold uppercase tracking-wider ${
                    movie.status === "now" ? "bg-emerald-400/15 text-emerald-300" : "bg-sky-400/15 text-sky-300"
                  }`}
                >
                  {movie.status === "now" ? "Now showing" : "Coming soon"}
                </span>
              </div>
              <h1 className="mt-5 font-display text-[clamp(2.5rem,6vw,4.5rem)] font-extrabold leading-[0.98] tracking-tight">
                {movie.title}
              </h1>
              <p className="mt-4 font-display text-xl text-gold-gradient md:text-2xl">{movie.tagline}</p>
            </Reveal>

            <Reveal delay={0.1}>
              <div className="mt-8 flex flex-wrap items-center gap-6">
                <RatingRing score={movie.rating} />
                <div className="grid grid-cols-2 gap-x-8 gap-y-4 text-sm sm:grid-cols-3">
                  <Meta icon={Clock} label="Duration" value={formatDuration(movie.durationMins)} />
                  <Meta icon={Clapperboard} label="Genre" value={movie.genres} />
                  <Meta icon={CalendarDays} label="Release" value={longDate(new Date(movie.releaseDate))} />
                </div>
              </div>
            </Reveal>

            <Reveal delay={0.15}>
              <p className="mt-8 max-w-2xl text-base leading-relaxed text-white/70">{movie.description}</p>
            </Reveal>

            <Reveal delay={0.2}>
              <div className="mt-8 grid gap-6 border-t border-line pt-8 sm:grid-cols-2">
                <div>
                  <p className="text-xs font-semibold uppercase tracking-[0.18em] text-white/40">Director</p>
                  <p className="mt-2 font-medium">{movie.director}</p>
                </div>
                <div>
                  <p className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.18em] text-white/40">
                    <Users className="h-3.5 w-3.5" /> Cast
                  </p>
                  <div className="mt-2 flex flex-wrap gap-2">
                    {castList.map((name) => (
                      <span key={name} className="rounded-full border border-line bg-white/[0.03] px-3 py-1 text-sm text-white/80">
                        {name}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            </Reveal>
          </div>
        </div>

        {/* Showtimes */}
        <section id="showtimes" className="mt-20 scroll-mt-28">
          <Reveal>
            <div className="mb-8 flex flex-col gap-2">
              <p className="text-xs font-semibold uppercase tracking-[0.22em] text-gold">
                {movie.status === "now" ? "Select a showtime" : "Release info"}
              </p>
              <h2 className="font-display text-3xl font-bold tracking-tight md:text-4xl">
                {movie.status === "now" ? "Showtimes near you" : "Get ready for the premiere"}
              </h2>
            </div>
          </Reveal>
          <Reveal delay={0.05}>
            <ShowtimePicker
              showtimes={showtimes}
              isComing={movie.status === "coming"}
              releaseDate={new Date(movie.releaseDate)}
              movieTitle={movie.title}
            />
          </Reveal>
        </section>
      </div>
    </main>
  );
}

function Meta({ icon: Icon, label, value }: { icon: typeof Clock; label: string; value: string }) {
  return (
    <div>
      <p className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.16em] text-white/40">
        <Icon className="h-3.5 w-3.5" /> {label}
      </p>
      <p className="mt-1.5 font-medium text-white/90">{value}</p>
    </div>
  );
}
