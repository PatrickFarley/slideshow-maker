import os
import azure.cognitiveservices.speech as speechsdk
import threading
import requests
import time
import re
import openai
from moviepy import ImageClip, AudioFileClip, concatenate_videoclips
import json


# SAS URL for the Azure Blob Storage audio file (WAV file)
SAS_URL = "..."

# Locale and resource credentials
LOCALE = "en-US"
SPEECH_KEY = os.environ.get('SPEECH_KEY')
ENDPOINT = os.environ.get('ENDPOINT')
openai.api_key = os.environ["OPENAI_API_KEY"]


# Configure the Speech SDK for detailed output and word-level timestamps
speech_config = speechsdk.SpeechConfig(subscription=SPEECH_KEY, endpoint=ENDPOINT)
speech_config.speech_recognition_language = "en-US"
speech_config.output_format = speechsdk.OutputFormat.Detailed
speech_config.request_word_level_timestamps()


# Submit a batch transcription job to Azure Speech service
# Returns the job location URL
def submit_transcription():
    endpoint = f"{ENDPOINT}speechtotext/v3.2/transcriptions?api-version=2024-11-15"
    headers = {
        "Ocp-Apim-Subscription-Key": SPEECH_KEY,
        "Content-Type": "application/json"
    }
    body = {
        "contentUrls": [SAS_URL],  # Use a list of file SAS URLs for batch transcription
        "locale": LOCALE,
        "displayName": "My Transcription",
        "properties": {
            "wordLevelTimestampsEnabled": True,
            "punctuationMode": "DictatedAndAutomatic",
            "profanityFilterMode": "Masked"
        },
        "timeToLiveHours": 48
    }
    r = requests.post(endpoint, headers=headers, json=body)
    r.raise_for_status()
    print("Transcription job submitted:", r.headers["Location"])
    return r.headers["Location"]

# Poll the job location until the transcription job is complete
# Returns the final job status ("Succeeded" or "Failed")
def poll(location):
    print("called poll")
    headers = {"Ocp-Apim-Subscription-Key": SPEECH_KEY}
    while True:
        r = requests.get(location, headers=headers)
        print("TRANSCRIPTION POLL RESPONSE:", r.json())  # Print job status and details
        r.raise_for_status()
        status = r.json()["status"]
        print("Status:", status)
        if status in ["Succeeded", "Failed"]:
            return status
        time.sleep(15)  # Wait before polling again

# Retrieve the transcription result file from the job's files endpoint
def get_result(location):
    print("called get_result")
    headers = {"Ocp-Apim-Subscription-Key": SPEECH_KEY}
    # Remove any query string from location before appending /files
    base_location = location.split('?')[0]
    files_url = f"{base_location}/files?api-version=3.2"
    r = requests.get(files_url, headers=headers)
    # r.raise_for_status()
    # print("FILES RESPONSE:", r.json())  # Print files metadata
    data = r.json()
    if "values" not in data:
        print("No 'values' key in response. Full response:", data)
        return None
    # Find the transcription result file and download it
    for file in data["values"]:
        if file["kind"] == "Transcription":
            result_url = file["links"]["contentUrl"]
            result = requests.get(result_url)
            result.raise_for_status()
            return result.json()
    return None

# Parse ISO 8601 duration string (e.g., 'PT0.72S') to seconds as float
def parse_offset(offset_str):
    match = re.match(r"PT([0-9.]+)S", offset_str)
    if match:
        return float(match.group(1))
    return 0.0


def generate_image(prompt):
    try:
        response = openai.images.generate(
            prompt=prompt,
            n=1,
            model="dall-e-3",
            style="natural",
            quality= "hd",
            size="1024x1024"  # or "512x512"
        )
        # print("Image generation response:", response)  # Debugging output
        json_response = json.loads(response.model_dump_json())
        #image_url = response['data'][0]['url']
        return json_response["data"][0]["url"]
    except Exception as e:
        print(f"Image generation failed: {e}")
        return "https://via.placeholder.com/1024"  # fallback image


def download_image(url, filename):
    """Download an image from a URL to a local file."""
    r = requests.get(url)
    r.raise_for_status()
    with open(filename, 'wb') as f:
        f.write(r.content)
    return filename


def download_audio(audio_url, filename):
    """Download the audio file from a URL to a local file."""
    r = requests.get(audio_url)
    r.raise_for_status()
    with open(filename, 'wb') as f:
        f.write(r.content)
    return filename


def create_slideshow(slides, audio_path, output_path, image_duration=3):
    """
    Create a video slideshow from slides [(transcript, image_url, start_time)],
    add the audio, and save to output_path.
    """
    image_files = []
    clips = []
    # Download images and create clips
    for idx, (transcript, image_url, start_time) in enumerate(slides):
        img_file = f"movie/slide_{idx}.png"
        download_image(image_url, img_file)
        image_files.append(img_file)
        # Determine duration for this slide
        if idx + 1 < len(slides):
            duration = slides[idx + 1][2] - start_time
        else:
            # Last slide: use audio duration or default
            audio = AudioFileClip(audio_path)
            duration = max(audio.duration - start_time, image_duration)
        # Create image clip
        clip = ImageClip(img_file).with_start(start_time).with_duration(duration)
        clips.append(clip)
    # Concatenate clips and add audio
    video = concatenate_videoclips(clips, method="compose")
    audio = AudioFileClip(audio_path)
    video = video.with_audio(audio)
    video.write_videofile(output_path, fps=24)
    print(f"Video saved to {output_path}")


# Main script execution
if __name__ == "__main__":
    # Submit a new transcription job
    location = submit_transcription()
    #location = "..."
    if poll(location) == "Succeeded":
        data = get_result(location)
        # List to store (transcript, image_url, start_time) tuples
        slides = []
        for phrase in data["recognizedPhrases"]:
            if phrase.get("channel", 0) == 0:
                transcript = phrase['nBest'][0]['display']
                # Get the start time of the first word in the phrase
                words = phrase['nBest'][0].get("words", [])
                if words:
                    start_time = parse_offset(words[0]["offset"])
                else:
                    start_time = 0.0
                # Generate image for the phrase
                image_url = generate_image("Generate an illustration of the following phrase: " + transcript)
                # optionally hardcode the image URL for testing
                # image_url = "..."

                print(f"Transcript: {transcript}")
                print(f"Image URL: {image_url}")
                print(f"Start time: {start_time}")
                # Save tuple
                slides.append((transcript, image_url, start_time))
        # Download the audio file (if needed)
        audio_path = download_audio(SAS_URL, "movie/audio.mp3")
        # Create the slideshow video
        create_slideshow(slides, audio_path, "movie/output_video.mp4")
    else:
        print("Transcription failed.")