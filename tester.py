from youtube_transcript_api import YouTubeTranscriptApi

video_id = "Gfr50f6ZBvo"

try:
    transcript = YouTubeTranscriptApi.get_transcript(
        video_id,
        languages=["en"]
    )

    text = " ".join(chunk["text"] for chunk in transcript)

    print(text)

except Exception as e:
    print(type(e).__name__, e)