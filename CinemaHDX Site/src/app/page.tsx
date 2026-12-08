import { getMoviesByStatus, getTheaters } from "@/lib/queries";
import { HeroCarousel } from "@/components/HeroCarousel";
import { HomeBrowser } from "@/components/HomeBrowser";
import { Reveal } from "@/components/Reveal";
import { MapPin, MousePointerClick, Armchair, Ticket } from "lucide-react";

export const dynamic = "force-dynamic";

export default async function HomePage() {
  const [nowMovies, comingMovies, theaters] = await Promise.all([
    getMoviesByStatus("now"),
    getMoviesByStatus("coming"),
    getTheaters(),
  ]);

  const featured = nowMovies.filter((m) => m.featured);
  const heroMovies = featured.length ? featured : nowMovies.slice(0, 3);
  const marqueeItems = [...nowMovies, ...comingMovies].map((m) => m.title);

  const steps = [
    { icon: MousePointerClick, title: "Pick a movie", text: "Browse the latest releases and find your favourite show." },
    { icon: MapPin, title: "Choose a cinema", text: "Select your theatre, format and a time that suits you." },
    { icon: Armchair, title: "Select your seats", text: "Pick from recliners, gold or classic seats on a live seat map." },
    { icon: Ticket, title: "Get your ticket", text: "Confirm instantly and find every booking in your account." },
  ];

  return (
    <main>
      <HeroCarousel movies={heroMovies} />

      {/* Marquee */}
      <div className="relative overflow-hidden border-y border-line bg-white/[0.02] py-5">
        <div className="flex w-max animate-marquee gap-12 whitespace-nowrap">
          {[...marqueeItems, ...marqueeItems].map((title, i) => (
            <span key={`${title}-${i}`} className="flex items-center gap-12 font-display text-lg font-semibold text-white/50">
              {title}
              <span className="text-gold">✦</span>
            </span>
          ))}
        </div>
      </div>

      <HomeBrowser nowMovies={nowMovies} comingMovies={comingMovies} />

      {/* How it works */}
      <section className="mx-auto max-w-7xl px-6 py-20">
        <Reveal>
          <div className="text-center">
            <p className="text-xs font-semibold uppercase tracking-[0.22em] text-gold">Simple & seamless</p>
            <h2 className="mt-2 font-display text-3xl font-bold tracking-tight md:text-4xl">Four steps to your seat</h2>
          </div>
        </Reveal>
        <div className="mt-12 grid gap-5 md:grid-cols-2 lg:grid-cols-4">
          {steps.map((step, i) => (
            <Reveal key={step.title} delay={i * 0.08}>
              <div className="glass group h-full rounded-3xl p-7 transition duration-500 hover:-translate-y-1 hover:border-gold/30">
                <div className="flex items-center justify-between">
                  <span className="grid h-12 w-12 place-items-center rounded-2xl bg-gradient-to-br from-[#f7c15c]/20 to-[#ff8a5b]/10 text-gold ring-1 ring-gold/20 transition group-hover:scale-110">
                    <step.icon className="h-5 w-5" />
                  </span>
                  <span className="font-display text-4xl font-bold text-white/10">0{i + 1}</span>
                </div>
                <h3 className="mt-6 font-display text-xl font-semibold">{step.title}</h3>
                <p className="mt-2 text-sm leading-relaxed text-muted">{step.text}</p>
              </div>
            </Reveal>
          ))}
        </div>
      </section>

      {/* Cinemas */}
      <section className="mx-auto max-w-7xl px-6 pb-12">
        <Reveal>
          <div className="mb-10">
            <p className="text-xs font-semibold uppercase tracking-[0.22em] text-gold">Our cinemas</p>
            <h2 className="mt-2 font-display text-3xl font-bold tracking-tight md:text-4xl">Premium screens across India</h2>
          </div>
        </Reveal>
        <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-4">
          {theaters.map((t, i) => (
            <Reveal key={t.id} delay={i * 0.07}>
              <div className="group relative h-full overflow-hidden rounded-3xl border border-line bg-surface p-6 transition duration-500 hover:-translate-y-1 hover:border-white/20">
                <div className="absolute -right-10 -top-10 h-32 w-32 rounded-full bg-gradient-to-br from-[#f7c15c]/25 to-transparent blur-2xl transition duration-700 group-hover:scale-150" />
                <p className="text-xs font-semibold uppercase tracking-[0.18em] text-gold">{t.city}</p>
                <h3 className="mt-3 font-display text-lg font-semibold leading-snug">{t.name}</h3>
                <p className="mt-2 text-sm text-muted">{t.address}</p>
                <p className="mt-5 border-t border-line pt-4 text-xs leading-relaxed text-white/50">{t.amenities}</p>
              </div>
            </Reveal>
          ))}
        </div>
      </section>
    </main>
  );
}
