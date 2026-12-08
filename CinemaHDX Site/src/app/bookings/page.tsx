import Image from "next/image";
import Link from "next/link";
import { redirect } from "next/navigation";
import type { ReactNode } from "react";
import { CalendarDays, Clock, MapPin, Armchair, Ticket } from "lucide-react";
import { getCurrentUser } from "@/lib/auth";
import { getUserBookings } from "@/lib/queries";
import { formatINR, formatTime, longDate } from "@/lib/format";
import { Reveal } from "@/components/Reveal";

export const dynamic = "force-dynamic";
export const metadata = { title: "My Bookings" };

export default async function BookingsPage() {
  const user = await getCurrentUser();
  if (!user) redirect("/login?next=/bookings");

  const bookings = await getUserBookings(user.id);
  const now = Date.now();
  const upcoming = bookings.filter((b) => b.startsAt.getTime() >= now);
  const past = bookings.filter((b) => b.startsAt.getTime() < now);

  return (
    <main className="mx-auto max-w-5xl px-6 pb-24 pt-32">
      <Reveal>
        <p className="text-xs font-semibold uppercase tracking-[0.22em] text-gold">Your account</p>
        <h1 className="mt-2 font-display text-4xl font-bold tracking-tight">My Bookings</h1>
        <p className="mt-2 text-sm text-muted">
          Hi {user.name.split(" ")[0]}, here are all your tickets in one place.
        </p>
      </Reveal>

      {bookings.length === 0 ? (
        <Reveal delay={0.1}>
          <div className="glass mt-12 flex flex-col items-center rounded-[28px] p-12 text-center">
            <span className="grid h-16 w-16 place-items-center rounded-2xl bg-gradient-to-br from-[#f7c15c]/20 to-[#ff8a5b]/10 text-gold ring-1 ring-gold/20">
              <Ticket className="h-7 w-7" />
            </span>
            <h2 className="mt-6 font-display text-2xl font-bold">No bookings yet</h2>
            <p className="mt-2 max-w-sm text-sm text-muted">Pick a movie and your favourite seats. Your tickets will appear here.</p>
            <Link href="/#now-showing" className="btn-gold mt-8 rounded-full px-7 py-3 text-sm">
              Browse movies
            </Link>
          </div>
        </Reveal>
      ) : (
        <div className="mt-12 space-y-12">
          {upcoming.length > 0 && (
            <Section title="Upcoming" count={upcoming.length}>
              {upcoming.map((b, i) => (
                <TicketCard key={b.id} booking={b} index={i} />
              ))}
            </Section>
          )}
          {past.length > 0 && (
            <Section title="Past" count={past.length}>
              {past.map((b, i) => (
                <TicketCard key={b.id} booking={b} index={i} past />
              ))}
            </Section>
          )}
        </div>
      )}
    </main>
  );
}

function Section({ title, count, children }: { title: string; count: number; children: ReactNode }) {
  return (
    <section>
      <div className="mb-5 flex items-center gap-3">
        <h2 className="font-display text-xl font-semibold">{title}</h2>
        <span className="rounded-full bg-white/10 px-2.5 py-0.5 text-xs font-semibold text-white/70">{count}</span>
      </div>
      <div className="space-y-5">{children}</div>
    </section>
  );
}

type Booking = Awaited<ReturnType<typeof getUserBookings>>[number];

function TicketCard({ booking, index, past = false }: { booking: Booking; index: number; past?: boolean }) {
  const seats = booking.seats.split(",");
  return (
    <Reveal delay={index * 0.08}>
      <article
        className={`group relative flex flex-col overflow-hidden rounded-[26px] border border-line bg-surface transition duration-500 hover:-translate-y-1 hover:border-white/20 md:flex-row ${
          past ? "opacity-60" : ""
        }`}
      >
        <div
          className="pointer-events-none absolute inset-0 opacity-40 blur-3xl transition duration-700 group-hover:opacity-60"
          style={{ background: `radial-gradient(circle at 0% 50%, ${booking.movieAccent}33, transparent 60%)` }}
        />

        {/* Main */}
        <div className="relative flex flex-1 gap-5 p-6">
          <div className="relative h-32 w-22 shrink-0 overflow-hidden rounded-xl sm:h-36 sm:w-24">
            <Image src={booking.moviePoster} alt="" fill sizes="96px" className="object-cover" />
          </div>
          <div className="min-w-0">
            <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-gold">{booking.format}</p>
            <h3 className="mt-1 truncate font-display text-2xl font-bold">{booking.movieTitle}</h3>
            <p className="mt-2 flex items-center gap-1.5 text-sm text-muted">
              <MapPin className="h-3.5 w-3.5 shrink-0" /> {booking.theaterName}, {booking.theaterCity}
            </p>
            <div className="mt-4 grid gap-3 text-sm sm:grid-cols-2">
              <p className="flex items-center gap-2 text-white/80">
                <CalendarDays className="h-4 w-4 text-white/40" /> {longDate(booking.startsAt)}
              </p>
              <p className="flex items-center gap-2 text-white/80">
                <Clock className="h-4 w-4 text-white/40" /> {formatTime(booking.startsAt)} · {booking.screen}
              </p>
            </div>
          </div>
        </div>

        {/* Perforation */}
        <div className="relative hidden w-px md:block">
          <div className="absolute inset-y-6 left-0 border-l border-dashed border-white/15" />
          <span className="absolute -top-3 left-1/2 h-6 w-6 -translate-x-1/2 rounded-full bg-ink" />
          <span className="absolute -bottom-3 left-1/2 h-6 w-6 -translate-x-1/2 rounded-full bg-ink" />
        </div>

        {/* Stub */}
        <div className="relative flex flex-col justify-between gap-5 border-t border-dashed border-white/15 p-6 md:w-64 md:border-t-0">
          <div>
            <p className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.16em] text-white/40">
              <Armchair className="h-3.5 w-3.5" /> Seats
            </p>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {seats.map((s) => (
                <span key={s} className="rounded-md bg-gold/15 px-2 py-1 text-xs font-semibold text-gold ring-1 ring-gold/25">
                  {s}
                </span>
              ))}
            </div>
          </div>
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-white/40">Booking code</p>
            <p className="mt-1 font-mono text-lg font-semibold tracking-[0.2em] text-white">{booking.code}</p>
          </div>
          <div className="flex items-end justify-between">
            <div>
              <p className="text-[11px] uppercase tracking-[0.16em] text-white/40">Paid</p>
              <p className="font-display text-xl font-bold">{formatINR(booking.totalAmount)}</p>
            </div>
            <span
              className={`rounded-full px-3 py-1 text-[11px] font-semibold uppercase tracking-wider ${
                past ? "bg-white/10 text-white/60" : "bg-emerald-400/15 text-emerald-300"
              }`}
            >
              {past ? "Attended" : "Confirmed"}
            </span>
          </div>
        </div>
      </article>
    </Reveal>
  );
}
