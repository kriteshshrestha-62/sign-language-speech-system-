// Speech still uses the FastAPI /api/speak endpoint (gTTS). Recognition and
// model status are local now (see src/recognition/).
export async function speak(text: string): Promise<void> {
  const res = await fetch("/api/speak", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? `Speech synthesis failed (${res.status})`);
  }
  const blob = await res.blob();
  await new Audio(URL.createObjectURL(blob)).play();
}
