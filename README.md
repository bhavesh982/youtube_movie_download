# YouTube Movie Downloader + Captions

This tool downloads a YouTube video as MP4 and creates captions:
- First choice: download available YouTube subtitles/auto-captions as `.srt`
- Fallback: transcribe the video audio with Whisper (`faster-whisper`)

## Setup (Windows PowerShell)

```powershell
cd "c:\hugging Face\youtube_movie_download"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

You also need FFmpeg installed (already available in your environment).

## Usage

Download video + try YouTube captions (English preferred):

```powershell
python yt_movie_downloader.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

Download video + auto-transcribe from audio if captions are missing:

```powershell
python yt_movie_downloader.py "https://www.youtube.com/watch?v=VIDEO_ID" --whisper-fallback
```

Hindi-focused example:

```powershell
python yt_movie_downloader.py "https://www.youtube.com/watch?v=VIDEO_ID" --caption-lang hi --whisper-fallback --whisper-language hi
```

Custom output folder:

```powershell
python yt_movie_downloader.py "https://www.youtube.com/watch?v=VIDEO_ID" --output-dir downloads_hindi
```

## Which Is Better: Website vs API vs Local Script?

- Website downloader:
  - Fast for one-off use
  - Often unreliable, ad-heavy, and risky
  - Can break frequently

- API/service:
  - Best for production apps and automation at scale
  - Usually paid, with quotas and auth setup
  - Better monitoring/retry/control

- This local script (recommended for your use case):
  - Good balance for personal/regular use
  - More stable and controllable than random websites
  - Lets you keep files and captions locally

## Important

Only download content you are authorized to use and follow YouTube terms, local laws, and copyright rules.
