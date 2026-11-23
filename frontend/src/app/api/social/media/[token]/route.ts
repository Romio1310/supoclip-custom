import { createProxyResponse, fetchBackend } from "@/server/backend-api";

const SAFE_TOKEN = /^[A-Za-z0-9_-]{16,64}$/;

export async function GET(
  request: Request,
  { params }: { params: Promise<{ token: string }> },
) {
  const { token } = await params;
  if (!SAFE_TOKEN.test(token)) {
    return Response.json({ detail: "Media not found" }, { status: 404 });
  }

  const upstream = await fetchBackend(`/social/media/${token}`, {
    method: "GET",
    extraHeaders: {
      ...(request.headers.get("range") ? { Range: request.headers.get("range") as string } : {}),
      ...(request.headers.get("if-range")
        ? { "If-Range": request.headers.get("if-range") as string }
        : {}),
    },
    cache: "no-store",
  });

  return createProxyResponse(upstream);
}

export async function HEAD(
  _request: Request,
  { params }: { params: Promise<{ token: string }> },
) {
  const { token } = await params;
  if (!SAFE_TOKEN.test(token)) {
    return new Response(null, { status: 404 });
  }

  const upstream = await fetchBackend(`/social/media/${token}`, {
    method: "GET",
    extraHeaders: { Range: "bytes=0-0" },
    cache: "no-store",
  });

  await upstream.body?.cancel().catch(() => undefined);

  const headers = new Headers(upstream.headers);
  headers.delete("content-encoding");
  const contentRange = headers.get("content-range");
  if (contentRange) {
    const totalSize = contentRange.split("/")[1];
    if (totalSize && totalSize !== "*") {
      headers.set("content-length", totalSize);
    }
    headers.delete("content-range");
  }

  const status = upstream.status === 206 ? 200 : upstream.status;
  return new Response(null, { status, headers });
}
