## Mergecast

Mergecast is a Python CLI that compresses multiple long-form podcasts into a single narrated briefing.

It does five things in sequence:

1. Reads podcast RSS feeds from `sources.txt`
2. Pulls each latest episode and transcribes audio
3. Generates a structured script with Gemini via OpenRouter
4. Synthesizes narration with ElevenLabs
5. Builds a YouTube-ready video (background + title/date + waveform)

It also supports direct YouTube upload for manual daily publishing.

## Requirements

- Python 3.12+
- `uv`
- `ffmpeg` in your PATH
- API keys for OpenRouter, AssemblyAI, and ElevenLabs
- Google OAuth client secrets (`client_secret.json`) for YouTube uploads

## Setup

1. Install dependencies:

```bash
uv sync
```

2. Create your local env file:

```bash
cp .env.template .env
```

3. Fill `.env` with real values:

- `OPENROUTER_API_KEY`
- `ASSEMBLYAI_API_KEY`
- `ELEVENLABS_API_KEY`
- `ELEVENLABS_VOICE_ID`
- `YOUTUBE_CLIENT_SECRETS_FILE` (path to OAuth client secrets JSON)
- `YOUTUBE_TOKEN_FILE` (where refresh token is stored)

## Daily Operator Workflow

This project is designed for manual daily operation.

### 1) Generate script + audio + video

```bash
uv run mergecast main sources.txt -t 45 --tts-concurrency 3 --with-video --video-background assets/background-youtube-1920x1080.png --video-title "Mergecast"
```

Outputs in `output/`:

- `mergecast_<timestamp>.md`
- `mergecast_<timestamp>.mp3`
- `mergecast_<timestamp>.mp4`

### 2) Run evals on latest script

```bash
uv run python -m evals.test_summarizer output 45
```

### 3) Upload an existing video to YouTube

```bash
uv run mergecast upload \
  output/mergecast_<timestamp>.mp4 \
  --title "Mergecast | March 03, 2026" \
  --description-file output/description.txt \
  --thumbnail output/mergecast_<timestamp>_thumbnail.png \
  --privacy public
```

## One-Command Publish (Generate + Upload)

Use this to run the full manual morning pipeline in one command.

```bash
uv run mergecast publish sources.txt -t 45 \
  --tts-concurrency 3 \
  --video-background assets/background-youtube-1920x1080.png \
  --video-title "Mergecast" \
  --privacy public
```

What it does:

- Runs the full generation pipeline
- Builds a strict YouTube title + description template
- Generates a 1280x720 thumbnail from your background image
- Uploads the new MP4 to YouTube
- Writes an upload manifest JSON beside the video

## Strict YouTube Metadata Template

Default title:

- `Mergecast | <Month Day, Year>`

Default description:

- One-line Mergecast summary
- Runtime target line

You can override with:

- `--youtube-title`
- `--youtube-description`

## Additional Commands

Generate video from existing audio + background:

```bash
uv run mergecast video output/mergecast_<timestamp>.mp3 assets/background-youtube-1920x1080.png
```

## YouTube OAuth Notes

On first upload, OAuth opens a browser for consent. After approval, token data is saved to `YOUTUBE_TOKEN_FILE` and reused on subsequent uploads.

Recommended defaults:

- Privacy: `public` (your preference)
- Category ID: `22` (People & Blogs)

## Troubleshooting

- Gemini request format error (`parts field`): keep OpenRouter path and provider configured in `.env`:
  - `OPENROUTER_MODEL=google/gemini-3.1-pro-preview`
  - `OPENROUTER_PROVIDER=google-ai-studio`
- Missing ffmpeg: install it and verify `ffmpeg -version`
- ElevenLabs errors: verify `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`
- YouTube upload errors: verify OAuth client file path and that YouTube Data API v3 is enabled in your Google project
