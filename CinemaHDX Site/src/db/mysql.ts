import { drizzle, type MySql2Database } from "drizzle-orm/mysql2";
import mysql, { type Pool as MySqlPool } from "mysql2/promise";
import * as mysqlSchema from "./mysql-schema";

const globalForMysql = globalThis as typeof globalThis & {
  __cinemaHdxMysqlPool?: MySqlPool;
  __cinemaHdxMysqlDb?: MySql2Database<typeof mysqlSchema>;
};

export function getMysqlPool(): MySqlPool {
  if (globalForMysql.__cinemaHdxMysqlPool) {
    return globalForMysql.__cinemaHdxMysqlPool;
  }
  const databaseUrl = process.env.DATABASE_URL;
  if (!databaseUrl) {
    throw new Error("DATABASE_URL is required");
  }
  const normalizedUrl = databaseUrl.replace(/^mysql2:\/\//i, "mysql://");
  const pool = mysql.createPool({
    uri: normalizedUrl,
    timezone: "Z",
    waitForConnections: true,
    connectionLimit: 10,
  });
  globalForMysql.__cinemaHdxMysqlPool = pool;
  return pool;
}

export function getMysqlDb(): MySql2Database<typeof mysqlSchema> {
  if (globalForMysql.__cinemaHdxMysqlDb) {
    return globalForMysql.__cinemaHdxMysqlDb;
  }
  const db = drizzle(getMysqlPool(), { schema: mysqlSchema, mode: "default" });
  globalForMysql.__cinemaHdxMysqlDb = db;
  return db;
}
