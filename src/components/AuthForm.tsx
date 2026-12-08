"use client";

import Link from "next/link";
import Image from "next/image";
import { useRouter } from "next/navigation";
import { useMemo, useState, type FormEvent, type ReactNode } from "react";
import { AnimatePresence, motion } from "motion/react";
import { AlertCircle, ArrowRight, Eye, EyeOff, Loader2, Mail, Sparkles, User, Lock, Check } from "lucide-react";

type Mode = "login" | "signup";

const DEMO = { email: "demo@cinemahdx.in", password: "password123" };

export function AuthForm({ mode, next }: { mode: Mode; next: string }) {
  const router = useRouter();
  const isSignup = mode === "signup";

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [errorKey, setErrorKey] = useState(0);

  const strength = useMemo(() => {
    let score = 0;
    if (password.length >= 8) score++;
    if (/[A-Z]/.test(password) && /[a-z]/.test(password)) score++;
    if (/\d/.test(password)) score++;
    if (/[^A-Za-z0-9]/.test(password)) score++;
    return score;
  }, [password]);

  const strengthLabel = ["Too short", "Weak", "Fair", "Good", "Strong"][strength];
  const strengthColor = ["bg-white/15", "bg-rose-400", "bg-amber-400", "bg-lime-400", "bg-emerald-400"][strength];

  function fail(message: string) {
    setError(message);
    setErrorKey((k) => k + 1);
  }

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError(null);

    if (isSignup && name.trim().length < 2) return fail("Please enter your full name.");
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) return fail("Please enter a valid email address.");
    if (isSignup && password.length < 8) return fail("Password must be at least 8 characters.");
    if (!isSignup && !password) return fail("Please enter your password.");

    setLoading(true);
    try {
      const res = await fetch(isSignup ? "/api/auth/signup" : "/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(isSignup ? { name, email, password } : { email, password }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setLoading(false);
        return fail(data.error ?? "Something went wrong. Please try again.");
      }
      router.replace(next);
      router.refresh();
    } catch {
      setLoading(false);
      fail("Network error. Please try again.");
    }
  }

  function fillDemo() {
    setEmail(DEMO.email);
    setPassword(DEMO.password);
    setError(null);
  }

  const stagger = {
    hidden: {},
    show: { transition: { staggerChildren: 0.08, delayChildren: 0.15 } },
  };
  const item = {
    hidden: { opacity: 0, y: 14 },
    show: { opacity: 1, y: 0, transition: { duration: 0.5, ease: [0.22, 1, 0.36, 1] as const } },
  };

  return (
    <div className="grid min-h-screen lg:grid-cols-2">
      {/* Cinematic panel */}
      <div className="relative hidden overflow-hidden border-r border-line lg:block">
        <Image src="/images/hero.jpg" alt="" fill priority sizes="50vw" className="object-cover opacity-50 animate-kenburns" />
        <div className="absolute inset-0 bg-gradient-to-br from-ink/40 via-ink/70 to-ink" />
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.9, delay: 0.2 }}
          className="relative flex h-full flex-col justify-between p-14"
        >
          <Link href="/" className="font-display text-2xl font-bold">
            Cinema<span className="text-gold-gradient">HDX</span>
          </Link>
          <div className="max-w-md">
            <p className="font-display text-4xl font-bold leading-tight">
              “Every great story <span className="text-gold-gradient">deserves the perfect seat.</span>”
            </p>
            <div className="mt-8 flex items-center gap-4">
              <div className="flex -space-x-3">
                {["/images/posters/pushpa-2-the-rule.jpg", "/images/posters/jailer.jpg", "/images/posters/shershaah.jpg"].map((src, i) => (
                  <motion.div
                    key={src}
                    initial={{ opacity: 0, x: -20 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ delay: 0.5 + i * 0.12 }}
                    className="relative h-14 w-10 overflow-hidden rounded-lg border-2 border-ink"
                  >
                    <Image src={src} alt="" fill sizes="40px" className="object-cover" />
                  </motion.div>
                ))}
              </div>
              <p className="text-sm text-white/60">Join thousands of moviegoers booking smarter.</p>
            </div>
          </div>
          <p className="text-xs text-white/35">© CinemaHDX Entertainment</p>
        </motion.div>
      </div>

      {/* Form */}
      <div className="relative flex items-center justify-center px-6 py-28 lg:py-16">
        <div className="pointer-events-none absolute left-1/2 top-0 h-72 w-72 -translate-x-1/2 rounded-full bg-gold/10 blur-[100px]" />

        <motion.div
          initial="hidden"
          animate="show"
          variants={stagger}
          className="relative w-full max-w-md"
        >
          <motion.div variants={item}>
            <Link href="/" className="font-display text-xl font-bold lg:hidden">
              Cinema<span className="text-gold-gradient">HDX</span>
            </Link>
            <p className="mt-8 text-xs font-semibold uppercase tracking-[0.22em] text-gold">
              {isSignup ? "New here?" : "Welcome back"}
            </p>
            <h1 className="mt-2 font-display text-4xl font-bold tracking-tight">
              {isSignup ? "Create your account" : "Sign in to continue"}
            </h1>
            <p className="mt-3 text-sm text-muted">
              {isSignup
                ? "Book movies, choose your seats and keep every ticket in one place."
                : "Access your bookings and continue where you left off."}
            </p>
          </motion.div>

          <motion.form variants={item} onSubmit={handleSubmit} noValidate className="glass mt-8 space-y-5 rounded-3xl p-7 sm:p-8">
            {isSignup && (
              <Field icon={User} label="Full name">
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  autoComplete="name"
                  placeholder="Aanya Sharma"
                  className="input"
                />
              </Field>
            )}

            <Field icon={Mail} label="Email">
              <input
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                autoComplete="email"
                placeholder="you@example.com"
                className="input"
              />
            </Field>

            <Field icon={Lock} label="Password">
              <input
                type={showPassword ? "text" : "password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoComplete={isSignup ? "new-password" : "current-password"}
                placeholder={isSignup ? "At least 8 characters" : "Your password"}
                className="input pr-12"
              />
              <button
                type="button"
                onClick={() => setShowPassword((v) => !v)}
                className="absolute right-3 top-1/2 grid h-8 w-8 -translate-y-1/2 place-items-center rounded-full text-white/50 transition hover:bg-white/10 hover:text-white"
                aria-label={showPassword ? "Hide password" : "Show password"}
              >
                {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </Field>

            {isSignup && (
              <div>
                <div className="flex h-1.5 gap-1.5">
                  {[1, 2, 3, 4].map((i) => (
                    <div key={i} className="relative flex-1 overflow-hidden rounded-full bg-white/10">
                      <motion.div
                        className={`absolute inset-y-0 left-0 rounded-full ${strength >= i ? strengthColor : ""}`}
                        initial={false}
                        animate={{ width: strength >= i ? "100%" : "0%" }}
                        transition={{ duration: 0.4 }}
                      />
                    </div>
                  ))}
                </div>
                <p className="mt-2 text-xs text-white/45">
                  Password strength: <span className="text-white/75">{password ? strengthLabel : "—"}</span>
                </p>
              </div>
            )}

            <AnimatePresence mode="wait">
              {error && (
                <motion.div
                  key={errorKey}
                  initial={{ opacity: 0, y: -8, x: 0 }}
                  animate={{ opacity: 1, y: 0, x: [0, -8, 8, -6, 6, 0] }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.45 }}
                  role="alert"
                  className="flex items-start gap-2 rounded-xl border border-rose-400/30 bg-rose-500/10 p-3 text-sm text-rose-200"
                >
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" /> {error}
                </motion.div>
              )}
            </AnimatePresence>

            <motion.button
              whileTap={{ scale: 0.98 }}
              type="submit"
              disabled={loading}
              className="btn-gold flex w-full items-center justify-center gap-2 rounded-full py-3.5 text-sm"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" /> Please wait…
                </>
              ) : (
                <>
                  {isSignup ? "Create account" : "Sign in"} <ArrowRight className="h-4 w-4" />
                </>
              )}
            </motion.button>

            {!isSignup && (
              <button
                type="button"
                onClick={fillDemo}
                className="flex w-full items-center justify-center gap-2 rounded-full border border-dashed border-gold/30 py-3 text-xs font-medium text-gold/90 transition hover:border-gold/60 hover:bg-gold/5"
              >
                <Sparkles className="h-3.5 w-3.5" /> Use demo account
              </button>
            )}
          </motion.form>

          <motion.p variants={item} className="mt-6 text-center text-sm text-muted">
            {isSignup ? "Already have an account?" : "New to CinemaHDX?"}{" "}
            <Link
              href={`${isSignup ? "/login" : "/signup"}${next !== "/" ? `?next=${encodeURIComponent(next)}` : ""}`}
              className="font-semibold text-gold transition hover:underline underline-offset-4"
            >
              {isSignup ? "Sign in" : "Create an account"}
            </Link>
          </motion.p>

          <motion.p variants={item} className="mt-8 flex items-center justify-center gap-2 text-xs text-white/35">
            <Check className="h-3.5 w-3.5" /> Passwords are securely hashed. Your data stays private.
          </motion.p>
        </motion.div>
      </div>

      <style>{`
        .input {
          width: 100%;
          border-radius: 9999px;
          border: 1px solid rgba(255,255,255,0.08);
          background: rgba(255,255,255,0.03);
          padding: 0.8rem 1rem 0.8rem 2.75rem;
          font-size: 0.9rem;
          color: #fff;
          outline: none;
          transition: border-color .25s, background .25s, box-shadow .25s;
        }
        .input::placeholder { color: rgba(255,255,255,0.3); }
        .input:focus {
          border-color: rgba(247,193,92,0.55);
          background: rgba(255,255,255,0.06);
          box-shadow: 0 0 0 4px rgba(247,193,92,0.12);
        }
      `}</style>
    </div>
  );
}

function Field({
  icon: Icon,
  label,
  children,
}: {
  icon: typeof Mail;
  label: string;
  children: ReactNode;
}) {
  return (
    <label className="block">
      <span className="mb-2 block text-xs font-semibold uppercase tracking-[0.14em] text-white/50">{label}</span>
      <div className="group relative">
        <Icon className="pointer-events-none absolute left-4 top-1/2 h-4 w-4 -translate-y-1/2 text-white/35 transition group-focus-within:text-gold" />
        {children}
      </div>
    </label>
  );
}
