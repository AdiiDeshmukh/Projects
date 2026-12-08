"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { AnimatePresence, motion, useScroll, useMotionValueEvent } from "motion/react";
import { Menu, X, LogOut, Film } from "lucide-react";

type NavUser = { name: string; email: string } | null;

const links = [
  { href: "/#now-showing", label: "Now Showing" },
  { href: "/#coming-soon", label: "Coming Soon" },
  { href: "/bookings", label: "My Bookings", requiresAuth: true },
];

export function Navbar({ user }: { user: NavUser }) {
  const pathname = usePathname();
  const router = useRouter();
  const { scrollY } = useScroll();
  const [scrolled, setScrolled] = useState(false);
  const [open, setOpen] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);

  useMotionValueEvent(scrollY, "change", (latest) => {
    setScrolled(latest > 24);
  });

  useEffect(() => {
    setOpen(false);
  }, [pathname]);

  async function handleLogout() {
    setLoggingOut(true);
    await fetch("/api/auth/logout", { method: "POST" });
    setLoggingOut(false);
    router.push("/");
    router.refresh();
  }

  const initials = user?.name
    .split(" ")
    .map((n) => n[0])
    .slice(0, 2)
    .join("")
    .toUpperCase();

  return (
    <motion.header
      initial={{ y: -80, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
      className="fixed inset-x-0 top-0 z-50 px-3 pt-3 sm:px-6"
    >
      <div
        className={`mx-auto flex h-16 max-w-7xl items-center justify-between rounded-2xl px-4 transition-all duration-500 sm:px-6 ${
          scrolled ? "glass shadow-[0_18px_50px_-20px_rgba(0,0,0,0.8)]" : "bg-transparent"
        }`}
      >
        <Link href="/" className="group flex items-center gap-2.5">
          <span className="relative grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-[#f7c15c] to-[#ff8a5b] shadow-[0_8px_24px_-8px_rgba(247,193,92,0.7)] transition-transform duration-500 group-hover:rotate-[-8deg] group-hover:scale-105">
            <Film className="h-4 w-4 text-[#0a0a0f]" strokeWidth={2.4} />
          </span>
          <span className="font-display text-xl font-bold tracking-tight">
            Cinema<span className="text-gold-gradient">HDX</span>
          </span>
        </Link>

        <nav className="hidden items-center gap-1 md:flex">
          {links
            .filter((l) => !l.requiresAuth || user)
            .map((link) => {
              const active = link.href === pathname || (link.href === "/bookings" && pathname.startsWith("/bookings"));
              return (
                <Link
                  key={link.href}
                  href={link.href}
                  className={`relative rounded-full px-4 py-2 text-sm font-medium transition-colors ${
                    active ? "text-white" : "text-white/60 hover:text-white"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="nav-pill"
                      className="absolute inset-0 -z-10 rounded-full bg-white/10"
                      transition={{ type: "spring", stiffness: 400, damping: 32 }}
                    />
                  )}
                  {link.label}
                </Link>
              );
            })}
        </nav>

        <div className="hidden items-center gap-3 md:flex">
          {user ? (
            <>
              <div className="flex items-center gap-2.5 rounded-full border border-line bg-white/[0.03] py-1 pl-1 pr-4">
                <span className="grid h-8 w-8 place-items-center rounded-full bg-gradient-to-br from-[#f7c15c] to-[#ff8a5b] text-xs font-bold text-[#0a0a0f]">
                  {initials}
                </span>
                <span className="text-sm font-medium text-white/90">{user.name.split(" ")[0]}</span>
              </div>
              <button
                onClick={handleLogout}
                disabled={loggingOut}
                className="grid h-9 w-9 place-items-center rounded-full border border-line text-white/70 transition hover:border-white/30 hover:text-white disabled:opacity-50"
                aria-label="Log out"
                title="Log out"
              >
                <LogOut className="h-4 w-4" />
              </button>
            </>
          ) : (
            <>
              <Link
                href="/login"
                className="rounded-full px-4 py-2 text-sm font-medium text-white/80 transition hover:text-white"
              >
                Sign in
              </Link>
              <Link
                href="/signup"
                className="btn-gold rounded-full px-5 py-2.5 text-sm"
              >
                Create account
              </Link>
            </>
          )}
        </div>

        <button
          className="grid h-10 w-10 place-items-center rounded-full border border-line md:hidden"
          onClick={() => setOpen((v) => !v)}
          aria-label="Toggle menu"
          aria-expanded={open}
        >
          {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ opacity: 0, y: -10, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -10, scale: 0.98 }}
            transition={{ duration: 0.25 }}
            className="glass mx-auto mt-2 max-w-7xl rounded-2xl p-4 md:hidden"
          >
            <div className="flex flex-col gap-1">
              {links
                .filter((l) => !l.requiresAuth || user)
                .map((link) => (
                  <Link
                    key={link.href}
                    href={link.href}
                    className="rounded-xl px-4 py-3 text-base font-medium text-white/85 hover:bg-white/5"
                  >
                    {link.label}
                  </Link>
                ))}
              <div className="mt-2 flex items-center gap-2 border-t border-line pt-3">
                {user ? (
                  <>
                    <span className="flex-1 text-sm text-white/70">Hi, {user.name.split(" ")[0]}</span>
                    <button onClick={handleLogout} className="rounded-full border border-line px-4 py-2 text-sm">
                      Log out
                    </button>
                  </>
                ) : (
                  <>
                    <Link href="/login" className="flex-1 rounded-full border border-line px-4 py-2.5 text-center text-sm">
                      Sign in
                    </Link>
                    <Link href="/signup" className="btn-gold flex-1 rounded-full px-4 py-2.5 text-center text-sm">
                      Sign up
                    </Link>
                  </>
                )}
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.header>
  );
}
