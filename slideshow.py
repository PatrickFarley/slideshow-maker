"""Turn a spoken audio recording into an illustrated slideshow video.

Pipeline:
  1. Transcribe the recording with Azure's fast transcription API, which
     returns each spoken phrase with its start time.
  2. Generate one illustration per phrase with OpenAI's image API.
  3. Show each illustration from the start of its phrase until the next
     phrase begins, over the original audio, and write an MP4.

Usage:
    uv run slideshow.py path/to/recording.wav
"""

import argparse
import base64
import json
import os
import sys
import textwrap
from pathlib import Path

import requests
from dotenv import load_dotenv
from moviepy import AudioFileClip, ImageClip, concatenate_videoclips
from openai import BadRequestError, OpenAI
from PIL import Image, ImageDraw, ImageFont

# Azure fast transcription API version. Fast transcription takes the audio
# file in the request body, so no blob storage is needed (limits: 2 hours
# and 300 MB per file).
TRANSCRIPTION_API_VERSION = "2024-11-15"

# Prompt prefix for each slide's illustration.
IMAGE_PROMPT = "Generate an illustration of the recorded phrase below. Don't draw text in the image, except for simple labeling if necessary. Don't depict the speaker of the phrase, just the content of the phrase itself. Here's the phrase: "

# Added after the phrase so the model knows what the recording is about
# (e.g. "shell" in a talk about tortoises means a tortoise shell).
CONTEXT_PROMPT = (
    "\n\nFor context only, here is the surrounding transcript of the recording. "
    "Use it to understand what the phrase refers to, but illustrate only the phrase above:\n"
)

# Most transcript characters sent as context with each image prompt. Short
# recordings fit whole; for long ones, the phrases nearest the slide are used.
CONTEXT_MAX_CHARS = 4000

# OpenAI image model used when IMAGE_MODEL isn't set. Sunburst is the
# detail-focused GPT Image 2.6 model; Flare is the faster sibling at the
# same price.
DEFAULT_IMAGE_MODEL = "gpt-image-2.6-sunburst"

# Error codes OpenAI returns when it refuses a prompt on content grounds.
# Only these fall back to a text slide; any other error stops the run.
REFUSAL_CODES = {"moderation_blocked", "content_policy_violation"}


def require_env(name):
    """Return an environment variable's value, or exit with a clear message."""
    value = os.environ.get(name, "").strip()
    if not value:
        sys.exit(f"Missing {name}. Set it in .env (see .env.example).")
    return value


def transcribe(audio_path, endpoint, key, locale):
    """Send the audio file to Azure fast transcription and return the JSON result."""
    url = (
        f"{endpoint.rstrip('/')}/speechtotext/transcriptions:transcribe"
        f"?api-version={TRANSCRIPTION_API_VERSION}"
    )
    definition = {"locales": [locale], "profanityFilterMode": "Masked"}
    with open(audio_path, "rb") as audio_file:
        response = requests.post(
            url,
            headers={"Ocp-Apim-Subscription-Key": key},
            files={
                "audio": (audio_path.name, audio_file),
                "definition": (None, json.dumps(definition), "application/json"),
            },
            timeout=600,
        )
    if not response.ok:
        sys.exit(f"Transcription failed ({response.status_code}): {response.text}")
    return response.json()


def phrases_from_transcript(transcript):
    """Return a list of (start_seconds, text) pairs, one per spoken phrase.

    Phrases that start at or before the previous phrase are dropped, since
    they would get a slide with zero length.
    """
    phrases = []
    for phrase in transcript.get("phrases", []):
        # In multichannel audio, keep only the first channel.
        if phrase.get("channel", 0) != 0:
            continue
        start = phrase["offsetMilliseconds"] / 1000
        if phrases and start <= phrases[-1][0]:
            continue
        phrases.append((start, phrase["text"]))
    return phrases


def transcript_context(phrases, index, max_chars=CONTEXT_MAX_CHARS):
    """Return the transcript around phrase `index`, at most `max_chars` long.

    Starts from the phrase itself and adds neighbors alternately before and
    after it until the limit is reached, so the result is the whole
    transcript when it fits and a window centered on the phrase when not.
    """
    texts = [text for _, text in phrases]
    first, last = index, index  # inclusive window bounds
    length = len(texts[index])
    while first > 0 or last < len(texts) - 1:
        grew = False
        if first > 0 and length + len(texts[first - 1]) + 1 <= max_chars:
            first -= 1
            length += len(texts[first]) + 1
            grew = True
        if last < len(texts) - 1 and length + len(texts[last + 1]) + 1 <= max_chars:
            last += 1
            length += len(texts[last]) + 1
            grew = True
        if not grew:
            break
    return " ".join(texts[first : last + 1])


def generate_image(client, model, size, text, context, out_path):
    """Generate an illustration of `text` and save it as a PNG.

    `context` is the surrounding transcript, sent so the model can tell
    what the phrase refers to. GPT image models return base64 data rather
    than a URL. If OpenAI
    refuses the phrase on content grounds, save a plain slide with the
    phrase written on it so the video still lines up with the audio. Any
    other error (bad key, unknown model, ...) is raised, since it would
    fail every slide the same way.
    """
    try:
        prompt = IMAGE_PROMPT + text + CONTEXT_PROMPT + context
        response = client.images.generate(model=model, prompt=prompt, size=size, n=1)
    except BadRequestError as error:
        if error.code not in REFUSAL_CODES:
            raise
        print(f"  Image refused, using a text slide instead: {error.message}")
        write_text_slide(text, size, out_path)
        return
    out_path.write_bytes(base64.b64decode(response.data[0].b64_json))


def write_text_slide(text, size, out_path):
    """Save a plain dark slide with `text` centered on it."""
    width, height = (int(n) for n in size.split("x"))
    image = Image.new("RGB", (width, height), (30, 30, 30))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=width // 20)
    wrapped = textwrap.fill(text, width=30)
    draw.multiline_text(
        (width / 2, height / 2), wrapped, font=font, fill="white",
        anchor="mm", align="center",
    )
    image.save(out_path)


def build_video(slides, audio_path, out_path):
    """Write an MP4 that shows each slide image until the next one starts.

    `slides` is a list of (start_seconds, image_path). The first slide is
    shown from time 0, so any silence before the first phrase doesn't push
    the slides ahead of the audio. The last slide runs to the end of the audio.
    """
    audio = AudioFileClip(str(audio_path))
    clips = []
    for index, (start, image_path) in enumerate(slides):
        clip_start = 0 if index == 0 else start
        if index + 1 < len(slides):
            clip_end = slides[index + 1][0]
        else:
            clip_end = max(audio.duration, start + 1)
        clips.append(ImageClip(str(image_path)).with_duration(clip_end - clip_start))

    video = concatenate_videoclips(clips, method="compose").with_audio(audio)
    # AAC audio plays in more players than MoviePy's MP3-in-MP4 default.
    video.write_videofile(str(out_path), fps=24, audio_codec="aac")
    video.close()
    audio.close()


def main():
    parser = argparse.ArgumentParser(
        description="Turn a spoken audio recording into an illustrated slideshow video."
    )
    parser.add_argument("audio", type=Path, help="audio file to transcribe (WAV, MP3, ...)")
    parser.add_argument(
        "-o", "--output-dir", type=Path,
        help="where to write slides and video (default: output/<audio file name>)",
    )
    parser.add_argument(
        "--locale", default=None,
        help="spoken language, e.g. en-US (default: SPEECH_LOCALE from .env, or en-US)",
    )
    args = parser.parse_args()

    # Credentials and settings come from .env (or real environment variables).
    load_dotenv()
    speech_key = require_env("SPEECH_KEY")
    speech_endpoint = require_env("SPEECH_ENDPOINT")
    require_env("OPENAI_API_KEY")  # read by the OpenAI client itself
    locale = args.locale or os.environ.get("SPEECH_LOCALE") or "en-US"
    image_model = os.environ.get("IMAGE_MODEL") or DEFAULT_IMAGE_MODEL
    image_size = os.environ.get("IMAGE_SIZE") or "1024x1024"

    if not args.audio.is_file():
        sys.exit(f"Audio file not found: {args.audio}")
    out_dir = args.output_dir or Path("output") / args.audio.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Transcribe, and keep the raw result for reference.
    print(f"Transcribing {args.audio} ...")
    transcript = transcribe(args.audio, speech_endpoint, speech_key, locale)
    (out_dir / "transcript.json").write_text(json.dumps(transcript, indent=2), encoding="utf-8")
    phrases = phrases_from_transcript(transcript)
    if not phrases:
        sys.exit("No speech was recognized in the recording.")
    print(f"Found {len(phrases)} phrases.")

    # 2. One illustration per phrase.
    print(f"Generating images with {image_model} ({image_size}) ...")
    client = OpenAI()
    slides = []
    for index, (start, text) in enumerate(phrases):
        print(f"[{index + 1}/{len(phrases)}] {start:7.2f}s  {text}")
        image_path = out_dir / f"slide_{index:02d}.png"
        context = transcript_context(phrases, index)
        generate_image(client, image_model, image_size, text, context, image_path)
        slides.append((start, image_path))

    # 3. Assemble the video.
    video_path = out_dir / f"{args.audio.stem}.mp4"
    build_video(slides, args.audio, video_path)
    print(f"Video saved to {video_path}")


if __name__ == "__main__":
    main()
