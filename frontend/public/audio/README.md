# Local Audio Clips

Place the five required MP3 clips here so speech playback works fully offline:

- `a.mp3` — mapped from `"अ"`
- `aa.mp3` — mapped from `"आ"`
- `i.mp3` — mapped from `"इ"`
- `ka.mp3` — mapped from `"क"`
- `kha.mp3` — mapped from `"ख"`

They are served at `/audio/<name>.mp3` and played sequentially by
`frontend/src/audio/localSpeaker.ts`. No backend or external TTS API is used.
