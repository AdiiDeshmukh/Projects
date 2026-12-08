import Link from "next/link";
import { Film } from "lucide-react";

export function Footer() {
  return (
    <footer className="relative mt-24 border-t border-line">
      <div className="mx-auto grid max-w-7xl gap-10 px-6 py-14 md:grid-cols-4">
        <div className="md:col-span-2">
          <div className="flex items-center gap-2.5">
            <span className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-[#f7c15c] to-[#ff8a5b]">
              <Film className="h-4.5 w-4.5 text-[#0a0a0f]" strokeWidth={2.4} />
            </span>
            <span className="font-display text-xl font-bold">
              Cinema<span className="text-gold-gradient">HDX</span>
            </span>
          </div>
          <p className="mt-4 max-w-sm text-sm leading-relaxed text-muted">
            Premium cinema experiences across India. Browse the latest blockbusters in Hindi, Tamil, Telugu, Kannada
            and Malayalam, choose your perfect seat and get tickets in seconds.
          </p>
        </div>
        <div>
          <h4 className="text-sm font-semibold uppercase tracking-[0.14em] text-white/80">Explore</h4>
          <ul className="mt-4 space-y-2.5 text-sm text-muted">
            <li><Link className="transition hover:text-white" href="/#now-showing">Now Showing</Link></li>
            <li><Link className="transition hover:text-white" href="/#coming-soon">Coming Soon</Link></li>
            <li><Link className="transition hover:text-white" href="/bookings">My Bookings</Link></li>
          </ul>
        </div>
        <div>
          <h4 className="text-sm font-semibold uppercase tracking-[0.14em] text-white/80">Cinemas</h4>
          <ul className="mt-4 space-y-2.5 text-sm text-muted">
            <li>Mumbai · Bengaluru</li>
            <li>New Delhi · Hyderabad</li>
            <li>Dolby Atmos · IMAX · 4DX</li>
          </ul>
        </div>
      </div>
      <div className="border-t border-line">
        <p className="mx-auto max-w-7xl px-6 py-6 text-xs text-white/40">
          © {new Date().getFullYear()} CinemaHDX Entertainment. Demo project for learning purposes.
        </p>
      </div>
    </footer>
  );
}
