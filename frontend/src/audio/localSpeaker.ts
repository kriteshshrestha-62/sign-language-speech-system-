export const LOCAL_AUDIO_CLIPS: Record<string, string> = {
  "अ": "/audio/a.mp3",
  "आ": "/audio/aa.mp3",
  "इ": "/audio/i.mp3",
  "क": "/audio/ka.mp3",
  "ख": "/audio/kha.mp3",
};

const LETTER_PAUSE_MS = 150;
const WORD_PAUSE_MS = 350;

function abortError(): Error {
  const err = new Error("Speech aborted");
  err.name = "AbortError";
  return err;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(abortError());
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(abortError());
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function playClip(src: string, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(abortError());
      return;
    }

    const audio = new Audio(src);

    const cleanup = () => {
      audio.removeEventListener("ended", onEnded);
      audio.removeEventListener("error", onError);
      signal?.removeEventListener("abort", onAbort);
    };

    const onEnded = () => {
      cleanup();
      resolve();
    };

    const onError = () => {
      cleanup();
      reject(new Error(`Missing audio clip: ${src}`));
    };

    const onAbort = () => {
      cleanup();
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
      reject(abortError());
    };

    audio.addEventListener("ended", onEnded);
    audio.addEventListener("error", onError);
    signal?.addEventListener("abort", onAbort, { once: true });

    if (signal?.aborted) {
      onAbort();
      return;
    }

    audio.play().catch((err: unknown) => {
      cleanup();
      const name = (err as { name?: string } | null)?.name;
      if (name === "NotSupportedError") {
        reject(new Error(`Missing audio clip: ${src}`));
        return;
      }
      const message = err instanceof Error ? err.message : String(err);
      reject(new Error(`Could not play audio clip ${src}: ${message}`));
    });
  });
}

export async function speakLocalText(
  text: string,
  signal?: AbortSignal,
): Promise<void> {
  const chars = Array.from(text);
  let playedAny = false;
  let pauseMs = LETTER_PAUSE_MS;

  for (const char of chars) {
    if (signal?.aborted) throw abortError();

    if (/\s/.test(char)) {
      if (playedAny) pauseMs = WORD_PAUSE_MS;
      continue;
    }

    const src = LOCAL_AUDIO_CLIPS[char];
    if (!src) {
      throw new Error(`No audio clip mapped for character: ${char}`);
    }

    if (playedAny) await sleep(pauseMs, signal);
    if (signal?.aborted) throw abortError();
    await playClip(src, signal);
    playedAny = true;
    pauseMs = LETTER_PAUSE_MS;
  }
}
