import { and, asc, desc, eq, gte } from "drizzle-orm";
import { getMysqlDb, getPgDb, isMySqlDatabase } from "@/db";
import * as pgSchema from "@/db/schema";
import * as mysqlSchema from "@/db/mysql-schema";

export async function getMoviesByStatus(status: "now" | "coming") {
  if (isMySqlDatabase()) {
    return getMysqlDb()
      .select()
      .from(mysqlSchema.movies)
      .where(eq(mysqlSchema.movies.status, status))
      .orderBy(desc(mysqlSchema.movies.featured), desc(mysqlSchema.movies.rating));
  }
  return getPgDb()
    .select()
    .from(pgSchema.movies)
    .where(eq(pgSchema.movies.status, status))
    .orderBy(desc(pgSchema.movies.featured), desc(pgSchema.movies.rating));
}

export async function getAllMovies() {
  if (isMySqlDatabase()) {
    return getMysqlDb()
      .select()
      .from(mysqlSchema.movies)
      .orderBy(desc(mysqlSchema.movies.featured), desc(mysqlSchema.movies.rating));
  }
  return getPgDb()
    .select()
    .from(pgSchema.movies)
    .orderBy(desc(pgSchema.movies.featured), desc(pgSchema.movies.rating));
}

export async function getMovieBySlug(slug: string) {
  if (isMySqlDatabase()) {
    const rows = await getMysqlDb()
      .select()
      .from(mysqlSchema.movies)
      .where(eq(mysqlSchema.movies.slug, slug))
      .limit(1);
    return rows[0] ?? null;
  }
  const rows = await getPgDb()
    .select()
    .from(pgSchema.movies)
    .where(eq(pgSchema.movies.slug, slug))
    .limit(1);
  return rows[0] ?? null;
}

export async function getShowtimesForMovie(movieId: number) {
  const cutoff = new Date(Date.now() - 30 * 60 * 1000);
  if (isMySqlDatabase()) {
    const { showtimes, theaters } = mysqlSchema;
    return getMysqlDb()
      .select({
        id: showtimes.id,
        startsAt: showtimes.startsAt,
        screen: showtimes.screen,
        format: showtimes.format,
        basePrice: showtimes.basePrice,
        theaterId: theaters.id,
        theaterName: theaters.name,
        theaterCity: theaters.city,
        theaterAddress: theaters.address,
        amenities: theaters.amenities,
      })
      .from(showtimes)
      .innerJoin(theaters, eq(showtimes.theaterId, theaters.id))
      .where(and(eq(showtimes.movieId, movieId), gte(showtimes.startsAt, cutoff)))
      .orderBy(asc(showtimes.startsAt));
  }
  const { showtimes, theaters } = pgSchema;
  return getPgDb()
    .select({
      id: showtimes.id,
      startsAt: showtimes.startsAt,
      screen: showtimes.screen,
      format: showtimes.format,
      basePrice: showtimes.basePrice,
      theaterId: theaters.id,
      theaterName: theaters.name,
      theaterCity: theaters.city,
      theaterAddress: theaters.address,
      amenities: theaters.amenities,
    })
    .from(showtimes)
    .innerJoin(theaters, eq(showtimes.theaterId, theaters.id))
    .where(and(eq(showtimes.movieId, movieId), gte(showtimes.startsAt, cutoff)))
    .orderBy(asc(showtimes.startsAt));
}

export async function getShowtimeDetail(showtimeId: number) {
  if (isMySqlDatabase()) {
    const { showtimes, movies, theaters } = mysqlSchema;
    const rows = await getMysqlDb()
      .select({
        id: showtimes.id,
        startsAt: showtimes.startsAt,
        screen: showtimes.screen,
        format: showtimes.format,
        basePrice: showtimes.basePrice,
        movieId: movies.id,
        movieSlug: movies.slug,
        movieTitle: movies.title,
        movieLanguage: movies.language,
        movieCertificate: movies.certificate,
        moviePoster: movies.posterUrl,
        movieAccent: movies.accent,
        theaterName: theaters.name,
        theaterCity: theaters.city,
      })
      .from(showtimes)
      .innerJoin(movies, eq(showtimes.movieId, movies.id))
      .innerJoin(theaters, eq(showtimes.theaterId, theaters.id))
      .where(eq(showtimes.id, showtimeId))
      .limit(1);
    return rows[0] ?? null;
  }
  const { showtimes, movies, theaters } = pgSchema;
  const rows = await getPgDb()
    .select({
      id: showtimes.id,
      startsAt: showtimes.startsAt,
      screen: showtimes.screen,
      format: showtimes.format,
      basePrice: showtimes.basePrice,
      movieId: movies.id,
      movieSlug: movies.slug,
      movieTitle: movies.title,
      movieLanguage: movies.language,
      movieCertificate: movies.certificate,
      moviePoster: movies.posterUrl,
      movieAccent: movies.accent,
      theaterName: theaters.name,
      theaterCity: theaters.city,
    })
    .from(showtimes)
    .innerJoin(movies, eq(showtimes.movieId, movies.id))
    .innerJoin(theaters, eq(showtimes.theaterId, theaters.id))
    .where(eq(showtimes.id, showtimeId))
    .limit(1);
  return rows[0] ?? null;
}

export async function getBookedSeatIds(showtimeId: number) {
  if (isMySqlDatabase()) {
    const rows = await getMysqlDb()
      .select({ seatId: mysqlSchema.bookedSeats.seatId })
      .from(mysqlSchema.bookedSeats)
      .where(eq(mysqlSchema.bookedSeats.showtimeId, showtimeId));
    return rows.map((r) => r.seatId);
  }
  const rows = await getPgDb()
    .select({ seatId: pgSchema.bookedSeats.seatId })
    .from(pgSchema.bookedSeats)
    .where(eq(pgSchema.bookedSeats.showtimeId, showtimeId));
  return rows.map((r) => r.seatId);
}

export async function getUserBookings(userId: number) {
  if (isMySqlDatabase()) {
    const { bookings, showtimes, movies, theaters } = mysqlSchema;
    return getMysqlDb()
      .select({
        id: bookings.id,
        code: bookings.code,
        seats: bookings.seats,
        totalAmount: bookings.totalAmount,
        createdAt: bookings.createdAt,
        startsAt: showtimes.startsAt,
        format: showtimes.format,
        screen: showtimes.screen,
        movieTitle: movies.title,
        moviePoster: movies.posterUrl,
        movieAccent: movies.accent,
        theaterName: theaters.name,
        theaterCity: theaters.city,
      })
      .from(bookings)
      .innerJoin(showtimes, eq(bookings.showtimeId, showtimes.id))
      .innerJoin(movies, eq(showtimes.movieId, movies.id))
      .innerJoin(theaters, eq(showtimes.theaterId, theaters.id))
      .where(eq(bookings.userId, userId))
      .orderBy(desc(showtimes.startsAt));
  }
  const { bookings, showtimes, movies, theaters } = pgSchema;
  return getPgDb()
    .select({
      id: bookings.id,
      code: bookings.code,
      seats: bookings.seats,
      totalAmount: bookings.totalAmount,
      createdAt: bookings.createdAt,
      startsAt: showtimes.startsAt,
      format: showtimes.format,
      screen: showtimes.screen,
      movieTitle: movies.title,
      moviePoster: movies.posterUrl,
      movieAccent: movies.accent,
      theaterName: theaters.name,
      theaterCity: theaters.city,
    })
    .from(bookings)
    .innerJoin(showtimes, eq(bookings.showtimeId, showtimes.id))
    .innerJoin(movies, eq(showtimes.movieId, movies.id))
    .innerJoin(theaters, eq(showtimes.theaterId, theaters.id))
    .where(eq(bookings.userId, userId))
    .orderBy(desc(showtimes.startsAt));
}

export async function getTheaters() {
  if (isMySqlDatabase()) {
    return getMysqlDb()
      .select()
      .from(mysqlSchema.theaters)
      .orderBy(asc(mysqlSchema.theaters.city), asc(mysqlSchema.theaters.name));
  }
  return getPgDb()
    .select()
    .from(pgSchema.theaters)
    .orderBy(asc(pgSchema.theaters.city), asc(pgSchema.theaters.name));
}
