import { createHash, randomBytes, scryptSync, timingSafeEqual } from "crypto";
import { cookies } from "next/headers";
import { and, eq, gt } from "drizzle-orm";
import { getMysqlDb, getPgDb, isMySqlDatabase } from "@/db";
import * as pgSchema from "@/db/schema";
import * as mysqlSchema from "@/db/mysql-schema";

export const SESSION_COOKIE = "cinemahdx_session";
const SESSION_DAYS = 30;

export function hashPassword(password: string) {
  const salt = randomBytes(16).toString("hex");
  const hash = scryptSync(password, salt, 64).toString("hex");
  return `${salt}:${hash}`;
}

export function verifyPassword(password: string, stored: string) {
  const [salt, hash] = stored.split(":");
  if (!salt || !hash) return false;
  const candidate = scryptSync(password, salt, 64);
  const expected = Buffer.from(hash, "hex");
  return expected.length === candidate.length && timingSafeEqual(expected, candidate);
}

function tokenToId(token: string) {
  return createHash("sha256").update(token).digest("hex");
}

export async function createSession(userId: number) {
  const token = randomBytes(32).toString("base64url");
  const expiresAt = new Date(Date.now() + SESSION_DAYS * 24 * 60 * 60 * 1000);
  const sessionId = tokenToId(token);

  if (isMySqlDatabase()) {
    await getMysqlDb().insert(mysqlSchema.sessions).values({ id: sessionId, userId, expiresAt });
  } else {
    await getPgDb().insert(pgSchema.sessions).values({ id: sessionId, userId, expiresAt });
  }

  const store = await cookies();
  store.set(SESSION_COOKIE, token, {
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production",
    path: "/",
    expires: expiresAt,
  });
}

export async function destroySession() {
  const store = await cookies();
  const token = store.get(SESSION_COOKIE)?.value;
  if (token) {
    const sessionId = tokenToId(token);
    if (isMySqlDatabase()) {
      await getMysqlDb()
        .delete(mysqlSchema.sessions)
        .where(eq(mysqlSchema.sessions.id, sessionId));
    } else {
      await getPgDb().delete(pgSchema.sessions).where(eq(pgSchema.sessions.id, sessionId));
    }
  }
  store.delete(SESSION_COOKIE);
}

export type CurrentUser = { id: number; name: string; email: string };

export async function getCurrentUser(): Promise<CurrentUser | null> {
  const store = await cookies();
  const token = store.get(SESSION_COOKIE)?.value;
  if (!token) return null;

  const sessionId = tokenToId(token);
  const now = new Date();

  if (isMySqlDatabase()) {
    const rows = await getMysqlDb()
      .select({
        id: mysqlSchema.users.id,
        name: mysqlSchema.users.name,
        email: mysqlSchema.users.email,
      })
      .from(mysqlSchema.sessions)
      .innerJoin(mysqlSchema.users, eq(mysqlSchema.sessions.userId, mysqlSchema.users.id))
      .where(
        and(eq(mysqlSchema.sessions.id, sessionId), gt(mysqlSchema.sessions.expiresAt, now)),
      )
      .limit(1);
    return rows[0] ?? null;
  }

  const rows = await getPgDb()
    .select({
      id: pgSchema.users.id,
      name: pgSchema.users.name,
      email: pgSchema.users.email,
    })
    .from(pgSchema.sessions)
    .innerJoin(pgSchema.users, eq(pgSchema.sessions.userId, pgSchema.users.id))
    .where(and(eq(pgSchema.sessions.id, sessionId), gt(pgSchema.sessions.expiresAt, now)))
    .limit(1);

  return rows[0] ?? null;
}
