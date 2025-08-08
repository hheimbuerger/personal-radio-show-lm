# Personal Radio Show LM

A Python CLI application for generating personal radio shows with AI integration.

## 🚀 Features

- AI scripting with OpenAI
  - Chat completions via `gpt-4.1-nano` with optional agent persona
  - Streaming Text-to-Speech with `gpt-4o-mini-tts`
- Audio assembly
  - Merge spoken segments and tracks into a single MP3 using `pydub`
  - Export final show as `sebastians_show.mp3`
- Content and data sources
  - News via NewsAPI (category or query-based)
  - Google Calendar announcements via OAuth (next events)
  - Music metadata via Mutagen + Wikipedia article lookup
- Cost and usage tracking
  - Unified token/character usage and cost estimator

## 📝 Environment Variables

Create a `.env` file in the project root with the following variables:

```env
# OpenAI
OPENAI_API_KEY=your_openai_api_key

# NewsAPI
NEWSAPI_KEY=your_newsapi_key
```

Google Calendar credentials:

- Download your OAuth client credentials JSON from Google Cloud Console.
- Save it to `.env.d/credentials.json` (the app will create `.env.d/token.json` on first auth).

## ▶️ Running

Generate a sample show (exports `sebastians_show.mp3`):

```bash
uv run python -m personal_radio_show.show
```

Notes:

- The sample show references MP3 files in a `music/` folder. Update paths in `personal_radio_show/show.py` or add those files.
- On Windows, audio playback for the TTS test uses the default player.

## 👥 Authors

Idea and all IP belongs to [@limbach](https://github.com/limbach).
LLM tamer: [@hheimbuerger](https://github.com/hheimbuerger)
Developer: SWE-1

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
