export const config = { runtime: "edge" };

declare const process: { env: Record<string, string | undefined> };

const DEFAULT_HF_ORIGIN = "https://cmd-hmn-atmos.hf.space";

function jsonError(status: number, detail: string): Response {
  return new Response(JSON.stringify({ detail }), {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });
}

function upstreamPath(pathname: string): string | null {
  if (pathname.startsWith("/api/assets/")) {
    return `/assets/${pathname.slice("/api/assets/".length)}`;
  }
  if (pathname.startsWith("/api/")) return pathname;
  return null;
}

export default async function handler(request: Request): Promise<Response> {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return jsonError(405, "Method Not Allowed");
  }

  const url = new URL(request.url);
  const path = upstreamPath(url.pathname);
  if (!path || path.includes("..")) {
    return jsonError(404, "Not Found");
  }

  const origin = (process.env.HF_SPACE_URL?.trim() || DEFAULT_HF_ORIGIN).replace(
    /\/$/,
    "",
  );
  const headers = new Headers();
  const token = (process.env.HF_TOKEN ?? "").trim();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const accept = request.headers.get("accept");
  if (accept) headers.set("Accept", accept);

  let upstream: Response;
  try {
    upstream = await fetch(`${origin}${path}${url.search}`, {
      method: request.method,
      headers,
    });
  } catch {
    return jsonError(502, "Hugging Face Space could not be reached.");
  }

  const responseHeaders = new Headers();
  for (const name of [
    "content-type",
    "cache-control",
    "etag",
    "last-modified",
  ]) {
    const value = upstream.headers.get(name);
    if (value) responseHeaders.set(name, value);
  }

  return new Response(upstream.body, {
    status: upstream.status,
    headers: responseHeaders,
  });
}
