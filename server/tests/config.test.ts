import { describe, expect, it } from "vitest";

import { loadConfig } from "../src/config.js";

describe("loadConfig", () => {
  it("uses safe defaults and leaves secrets/URIs undefined when unset", () => {
    const config = loadConfig({});

    expect(config.SERVER_PORT).toBe(4000);
    expect(config.CLIENT_ORIGIN).toBe("http://localhost:5173");
    expect(config.JWT_SECRET).toBeUndefined();
    expect(config.SERVICE_TOKEN).toBeUndefined();
    expect(config.MONGODB_URI).toBeUndefined();
  });

  it("treats empty strings for optional secrets as undefined", () => {
    const config = loadConfig({
      JWT_SECRET: "",
      SERVICE_TOKEN: "   ",
      MONGODB_URI: "",
    });

    expect(config.JWT_SECRET).toBeUndefined();
    expect(config.SERVICE_TOKEN).toBeUndefined();
    expect(config.MONGODB_URI).toBeUndefined();
  });

  it("parses provided env variables", () => {
    const config = loadConfig({
      SERVER_PORT: "4500",
      CLIENT_ORIGIN: "https://example.com",
      JWT_SECRET: "test-jwt-secret",
      SERVICE_TOKEN: "test-service-token",
      MONGODB_URI: "mongodb://localhost:27017/repovoice",
    });

    expect(config.SERVER_PORT).toBe(4500);
    expect(config.CLIENT_ORIGIN).toBe("https://example.com");
    expect(config.JWT_SECRET).toBe("test-jwt-secret");
    expect(config.SERVICE_TOKEN).toBe("test-service-token");
    expect(config.MONGODB_URI).toBe("mongodb://localhost:27017/repovoice");
  });

  it("rejects invalid SERVER_PORT", () => {
    expect(() => loadConfig({ SERVER_PORT: "not-a-port" })).toThrow();
  });
});
