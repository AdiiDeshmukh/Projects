import { drizzle, type NodePgDatabase } from "drizzle-orm/node-postgres";
import { Pool } from "pg";
export { getMysqlDb, getMysqlPool } from "./mysql";

export function isMySqlDatabase(): boolean {
  const url = process.env.DATABASE_URL ?? "";
  return /^mysql2?:\/\//i.test(url.trim());
}

export function isUniqueViolation(err: unknown): boolean {
  if (typeof err !== "object" || err === null) return false;
  const record = err as { code?: unknown; errno?: unknown; cause?: unknown };
  if (record.code === "23505" || record.code === "ER_DUP_ENTRY" || record.errno === 1062) {
    return true;
  }
  if (record.cause && record.cause !== err) {
    return isUniqueViolation(record.cause);
  }
  return false;
}

const databaseUrl = process.env.DATABASE_URL;

if (!databaseUrl) {
  throw new Error("DATABASE_URL is required");
}

const globalForDb = globalThis as typeof globalThis & {
  __arenaNextJsPostgresqlPool?: Pool;
  __arenaNextJsPostgresqlDb?: NodePgDatabase;
};

export function getPgPool(): Pool {
  if (globalForDb.__arenaNextJsPostgresqlPool) {
    return globalForDb.__arenaNextJsPostgresqlPool;
  }
  const pgPool = new Pool({
    connectionString: process.env.DATABASE_URL,
  });
  globalForDb.__arenaNextJsPostgresqlPool = pgPool;
  return pgPool;
}

export function getPgDb(): NodePgDatabase {
  if (globalForDb.__arenaNextJsPostgresqlDb) {
    return globalForDb.__arenaNextJsPostgresqlDb;
  }
  const pgDb = drizzle(getPgPool());
  globalForDb.__arenaNextJsPostgresqlDb = pgDb;
  return pgDb;
}

// Keep direct `pool` and `db` exports working when running against PostgreSQL
// without constructing a PostgreSQL pool against a mysql:// URL.
export const pool = !isMySqlDatabase() ? getPgPool() : (undefined as unknown as Pool);
export const db = !isMySqlDatabase() ? getPgDb() : (undefined as unknown as NodePgDatabase);
