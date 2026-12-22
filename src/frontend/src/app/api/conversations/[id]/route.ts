import { NextRequest, NextResponse } from "next/server";

import { proxyToBackend } from "@/lib/backendProxy";
import { getCaller } from "@/lib/currentCaller";

export const maxDuration = 60;

// One saved chat with its messages. The backend only returns it if it
// belongs to the signed-in user.
export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  const { userId, emailSha256 } = await getCaller();
  if (!userId) {
    return NextResponse.json({ detail: "Conversation not found." }, { status: 404 });
  }
  const { id } = await params;
  return proxyToBackend(request.headers, {
    path: ["conversations", id],
    method: "GET",
    userId,
    isAdmin: false,
    emailSha256,
  });
}

// Delete one of the signed-in user's saved chats (404 if it isn't theirs).
export async function DELETE(
  request: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  const { userId, emailSha256 } = await getCaller();
  if (!userId) {
    return NextResponse.json({ detail: "Conversation not found." }, { status: 404 });
  }
  const { id } = await params;
  return proxyToBackend(request.headers, {
    path: ["conversations", id],
    method: "DELETE",
    userId,
    isAdmin: false,
    emailSha256,
  });
}
