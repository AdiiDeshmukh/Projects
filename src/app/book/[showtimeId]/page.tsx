import Link from "next/link";
import { notFound, redirect } from "next/navigation";
import { ArrowLeft, Check } from "lucide-react";
import { getCurrentUser } from "@/lib/auth";
import { getBookedSeatIds, getShowtimeDetail } from "@/lib/queries";
import { SeatSelector } from "@/components/SeatSelector";
import { Reveal } from "@/components/Reveal";

export const dynamic = "force-dynamic";

type Props = { params: Promise<{ showtimeId: string }> };

export const metadata = { title: "Select your seats" };

export default async function BookingPage({ params }: Props) {
  const { showtimeId: raw } = await params;
  const showtimeId = Number(raw);
  if (!Number.isInteger(showtimeId) || showtimeId <= 0) notFound();

  const user = await getCurrentUser();
  if (!user) redirect(`/login?next=${encodeURIComponent(`/book/${showtimeId}`)}`);

  const show = await getShowtimeDetail(showtimeId);
  if (!show) notFound();

  const bookedSeats = await getBookedSeatIds(showtimeId);
  const hasStarted = show.startsAt.getTime() < Date.now();

  const steps = ["Movie", "Seats", "Payment"];

  return (
    <main className="relative mx-auto max-w-7xl px-6 pb-32 pt-32">
      <Reveal>
        <div className="flex flex-col gap-6 md:flex-row md:items-end md:justify-between">
          <div>
            <Link
              href={`/movies/${show.movieSlug}`}
              className="group inline-flex items-center gap-2 text-sm text-white/60 transition hover:text-white"
            >
              <ArrowLeft className="h-4 w-4 transition-transform group-hover:-translate-x-1" /> Back to {show.movieTitle}
            </Link>
            <h1 className="mt-4 font-display text-3xl font-bold tracking-tight md:text-4xl">Select your seats</h1>
            <p className="mt-2 text-sm text-muted">
              {show.theaterName}, {show.theaterCity} · {show.format} · {show.screen}
            </p>
          </div>

          <ol className="flex items-center gap-2 text-sm">
            {steps.map((step, i) => (
              <li key={step} className="flex items-center gap-2">
                <span
                  className={`grid h-7 w-7 place-items-center rounded-full text-xs font-bold ${
                    i === 1 ? "bg-gradient-to-br from-[#f7c15c] to-[#ff8a5b] text-[#0a0a0f]" : i === 0 ? "bg-white/15 text-white" : "border border-line text-white/40"
                  }`}
                >
                  {i === 0 ? <Check className="h-3.5 w-3.5" strokeWidth={3} /> : i + 1}
                </span>
                <span className={i === 1 ? "font-medium text-white" : "text-white/45"}>{step}</span>
                {i < steps.length - 1 && <span className="mx-1 h-px w-6 bg-white/15" />}
              </li>
            ))}
          </ol>
        </div>
      </Reveal>

      <div className="mt-10">
        {hasStarted ? (
          <div className="glass rounded-3xl p-12 text-center">
            <p className="font-display text-xl font-semibold">This show has already started</p>
            <p className="mt-2 text-sm text-muted">Please pick an upcoming showtime.</p>
            <Link href={`/movies/${show.movieSlug}`} className="btn-gold mt-6 inline-flex rounded-full px-6 py-3 text-sm">
              See showtimes
            </Link>
          </div>
        ) : (
          <SeatSelector
            showtimeId={show.id}
            basePrice={show.basePrice}
            movie={{
              title: show.movieTitle,
              language: show.movieLanguage,
              certificate: show.movieCertificate,
              poster: show.moviePoster,
            }}
            theater={{ name: show.theaterName, city: show.theaterCity }}
            startsAt={show.startsAt}
            screen={show.screen}
            format={show.format}
            bookedSeats={bookedSeats}
          />
        )}
      </div>
    </main>
  );
}
