import { eq } from "drizzle-orm";
import { getMysqlDb, getPgDb, isMySqlDatabase, isUniqueViolation } from "@/db";
import * as pgSchema from "@/db/schema";
import * as mysqlSchema from "@/db/mysql-schema";
import { createSession, hashPassword } from "@/lib/auth";

export const dynamic = "force-dynamic";

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export async function POST(request: Request) {
  let body: { name?: unknown; email?: unknown; password?: unknown };
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Invalid request." }, { status: 400 });
  }

  const name = typeof body.name === "string" ? body.name.trim() : "";
  const email = typeof body.email === "string" ? body.email.trim().toLowerCase() : "";
  const password = typeof body.password === "string" ? body.password : "";

  if (name.length < 2) {
    return Response.json({ error: "Please enter your full name." }, { status: 400 });
  }
  if (!EMAIL_RE.test(email)) {
    return Response.json({ error: "Please enter a valid email address." }, { status: 400 });
  }
  if (password.length < 8) {
    return Response.json({ error: "Password must be at least 8 characters." }, { status: 400 });
  }

  const useMysql = isMySqlDatabase();
  const existing = useMysql
    ? await getMysqlDb()
        .select({ id: mysqlSchema.users.id })
        .from(mysqlSchema.users)
        .where(eq(mysqlSchema.users.email, email))
        .limit(1)
    : await getPgDb()
        .select({ id: pgSchema.users.id })
        .from(pgSchema.users)
        .where(eq(pgSchema.users.email, email))
        .limit(1);

  if (existing.length) {
    return Response.json(
      { error: "An account with this email already exists. Try signing in." },
      { status: 409 },
    );
  }

  try {
    const passwordHash = hashPassword(password);
    let userId: number;

    if (useMysql) {
      const [inserted] = await getMysqlDb()
        .insert(mysqlSchema.users)
        .values({ name, email, passwordHash })
        .$returningId();
      userId = inserted.id;
    } else {
      const [inserted] = await getPgDb()
        .insert(pgSchema.users)
        .values({ name, email, passwordHash })
        .returning({ id: pgSchema.users.id });
      userId = inserted.id;
    }

    await createSession(userId);
    return Response.json({ user: { name, email } }, { status: 201 });
  } catch (err) {
    if (isUniqueViolation(err)) {
      return Response.json(
        { error: "An account with this email already exists. Try signing in." },
        { status: 409 },
      );
    }
    console.error(err);
    return Response.json(
      { error: "Could not create your account. Please try again." },
      { status: 500 },
    );
  }
}
