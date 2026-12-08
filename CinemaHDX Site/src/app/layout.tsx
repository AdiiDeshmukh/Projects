import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";
import { Navbar } from "@/components/Navbar";
import { Footer } from "@/components/Footer";
import { getCurrentUser } from "@/lib/auth";

export const metadata: Metadata = {
  title: {
    default: "CinemaHDX | Book Movie Tickets & Pick Your Seats",
    template: "%s | CinemaHDX",
  },
  description:
    "Discover the latest Indian blockbusters, pick your favourite seats and book tickets in seconds.",
};

export default async function RootLayout({ children }: { children: ReactNode }) {
  const user = await getCurrentUser();

  return (
    <html lang="en">
      <body className="antialiased">
        <Navbar user={user ? { name: user.name, email: user.email } : null} />
        <div className="min-h-screen">{children}</div>
        <Footer />
      </body>
    </html>
  );
}
