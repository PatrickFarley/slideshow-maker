# slideshow-maker

Turns a spoken audio recording into an illustrated slideshow video. Each spoken phrase becomes a slide with an AI-generated picture of what was said, and each slide stays on screen until the next phrase begins.

![The six slides generated from the sample recording, a 35-second talk about Galápagos tortoises](examples/tortoise/slides.jpg)

The slides above come from the 35-second sample recording, `audio/recording.wav`. Watch the finished video: [`examples/tortoise/tortoise.mp4`](examples/tortoise/tortoise.mp4).

## How it works

`slideshow.py` runs one pipeline:

1. **Transcribe.** It uploads the audio file to Azure's [fast transcription API](https://learn.microsoft.com/azure/ai-services/speech-service/fast-transcription-create), which returns each spoken phrase with its start time.
2. **Illustrate.** For each phrase it asks OpenAI's image API for a picture of what the phrase describes, without text or the speaker. The prompt also includes the surrounding transcript, so a phrase like "shell size varies" in a talk about tortoises gets tortoise shells, not seashells. (Short recordings send the whole transcript; long ones send up to 4,000 characters around the phrase.) If OpenAI refuses a phrase on content grounds, that slide shows the phrase as text instead; any other error stops the run.
3. **Assemble.** It shows each picture from the start of its phrase until the next phrase begins, adds the original audio, and writes an MP4 with MoviePy.

## Setup

You need [uv](https://docs.astral.sh/uv/), an [Azure Speech resource](https://portal.azure.com/#create/Microsoft.CognitiveServicesSpeechServices), and an [OpenAI API key](https://platform.openai.com/api-keys).

```bash
uv sync
cp .env.example .env
```

Then fill in `.env`:

| Variable          | Required | Meaning                                                              |
|-------------------|----------|----------------------------------------------------------------------|
| `SPEECH_KEY`      | yes      | Azure Speech resource key                                            |
| `SPEECH_ENDPOINT` | yes      | Azure Speech endpoint, e.g. `https://eastus.api.cognitive.microsoft.com/` |
| `OPENAI_API_KEY`  | yes      | OpenAI API key                                                       |
| `SPEECH_LOCALE`   | no       | Spoken language (default `en-US`)                                    |
| `IMAGE_MODEL`     | no       | OpenAI image model (default `gpt-image-2.6-sunburst`; `gpt-image-2.6-flare` is faster at the same price) |
| `IMAGE_SIZE`      | no       | Image size (default `1024x1024`)                                     |

`.env` is gitignored. Variables already set in your environment take precedence over it.

## Usage

```bash
uv run slideshow.py audio/recording.wav
```

Output goes to `output/<audio file name>/`: one `slide_NN.png` per phrase, `transcript.json` (the raw Azure response), and `<audio file name>.mp4`. Use `-o DIR` to pick another folder and `--locale` to override the language.

Audio files can be up to 2 hours long and 300 MB (fast transcription's limits).

Each phrase costs one image generation, and each image takes about a minute with the default model, one after another. The 35-second sample has 6 phrases and takes about 5 minutes; expect roughly 10 phrases per minute of speech. For faster drafts, set `IMAGE_MODEL=gpt-image-2.6-flare`.

## License

[MIT](LICENSE)
