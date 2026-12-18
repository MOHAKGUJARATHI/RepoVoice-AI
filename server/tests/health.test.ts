import request from "supertest";
import { describe, expect, it } from "vitest";

import { createApp } from "../src/app.js";

describe("GET /health", () => {
  it("returns ok status for server", async () => {
    const app = createApp();
    const res = await request(app).get("/health");

    expect(res.status).toBe(200);
    expect(res.body).toEqual({ status: "ok", service: "server" });
  });

  it("allows configured CLIENT_ORIGIN via CORS", async () => {
    const app = createApp({
      SERVER_PORT: 4000,
      CLIENT_ORIGIN: "http://localhost:5173",
      JWT_SECRET: undefined,
      SERVICE_TOKEN: undefined,
      MONGODB_URI: undefined,
    });
    const res = await request(app)
      .get("/health")
      .set("Origin", "http://localhost:5173");

    expect(res.status).toBe(200);
    expect(res.headers["access-control-allow-origin"]).toBe(
      "http://localhost:5173",
    );
  });
});
