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

## Simple Hindi Narration Maker

Use this as the main entry point. It hides the comparison tools and creates:

- Hindi narration timeline JSON
- Hindi SRT captions
- Edge TTS Hindi narration audio
- Dubbed MP4 video

Quick 10-chunk preview from YouTube:

```powershell
python make_hindi_narration.py "https://www.youtube.com/watch?v=VIDEO_ID" --limit 10 --overwrite --open-output
```

Use a local video and local captions:

```powershell
python make_hindi_narration.py ".\downloads\video.mp4" --caption-file ".\downloads\video.en.srt" --limit 10 --overwrite --open-output
```

For a full video, remove `--limit 10`:

```powershell
python make_hindi_narration.py "https://www.youtube.com/watch?v=VIDEO_ID" --overwrite --open-output
```

By default it auto-selects a translation engine: local `qwen2.5:7b` in Ollama if
installed, otherwise Sarvam if `SARVAM_API_KEY` exists in `.env`. Edge TTS is used
for free narration audio.

Local no-credit setup:

```powershell
ollama pull qwen2.5:7b
python make_hindi_narration.py "https://www.youtube.com/watch?v=VIDEO_ID" --engine ollama --ollama-model qwen2.5:7b --limit 10 --overwrite --open-output
```

Voice options:

```powershell
python make_hindi_narration.py "https://www.youtube.com/watch?v=VIDEO_ID" --voice female --edge-rate +8% --limit 10 --overwrite
python make_hindi_narration.py "https://www.youtube.com/watch?v=VIDEO_ID" --voice male --edge-rate +8% --limit 10 --overwrite
```

The bigger scripts below are still available when you want lower-level control.

## Download Video And Captions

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

## Paraphrase Captions While Keeping the Same Timeline

After you have an `.srt` file, you can create a paraphrased caption file that keeps
the exact same start/end timestamps:

```powershell
$caption = Get-ChildItem .\downloads\*.srt | Select-Object -First 1
python paraphrase_captions.py $caption.FullName --provider copy
```

`copy` is a dry run: it proves the timeline/export works without calling a model.

To paraphrase with OpenAI:

```powershell
$env:OPENAI_API_KEY="YOUR_API_KEY"
$caption = Get-ChildItem .\downloads\*.srt | Select-Object -First 1
python paraphrase_captions.py $caption.FullName --provider openai --model YOUR_OPENAI_MODEL --overwrite
```

To paraphrase with a local Ollama model:

```powershell
ollama pull llama3.1
$caption = Get-ChildItem .\downloads\*.srt | Select-Object -First 1
python paraphrase_captions.py $caption.FullName --provider ollama --model llama3.1 --overwrite
```

Outputs:

- `.paraphrased.srt`: same timestamps, paraphrased caption text
- `.paraphrased.timeline.json`: timed script for a future text-to-speech step
- `.paraphrase-cache.json`: cached model results so interrupted runs can resume

The paraphrased captions preserve cue-level timing. For voice-over audio, the next
step is to generate TTS per cue and assemble those clips into a synced track.

## Compare Hindi TTS: Sarvam Bulbul vs ElevenLabs

Use the same paraphrased timeline to generate side-by-side audio from Sarvam and
ElevenLabs:

Put your local keys in `.env` next to `tts_compare.py`:

```dotenv
SARVAM_API_KEY=YOUR_SARVAM_API_KEY
ELEVENLABS_API_KEY=YOUR_ELEVENLABS_API_KEY
ELEVENLABS_VOICE_ID=YOUR_ELEVENLABS_HINDI_OR_DESI_VOICE_ID
```

The `.env` file is ignored by git. Existing shell environment variables still
win if they are already set.

```powershell
$timeline = Get-ChildItem .\downloads\*.paraphrased.timeline.json | Select-Object -First 1
python tts_compare.py $timeline.FullName --provider both --limit 10
```

Start with `--limit 10` so you can compare a small sample before spending credits
on the full video. The script creates:

- `tts_outputs/.../sarvam/sarvam.aligned.mp3`
- `tts_outputs/.../elevenlabs/elevenlabs.aligned.mp3`
- `tts_outputs/.../comparison.html`
- per-cue clips and `manifest.json` files for each provider

When you like the voices, run the full timeline:

```powershell
python tts_compare.py $timeline.FullName --provider both --overwrite
```

For smoother Hindi narration from the original overlapping YouTube captions,
first rebuild a sentence-level Hindi timeline:

```powershell
$srt = Get-ChildItem .\downloads\*.en.srt | Select-Object -First 1
python prepare_hindi_narration.py $srt.FullName --limit 5 --text-engine sarvam-chat --narration-style hinglish --narration-tense past --overwrite

$hindiTimeline = Get-ChildItem .\downloads\*.hi.narration.timeline.json | Select-Object -First 1
python tts_compare.py $hindiTimeline.FullName --provider sarvam --sarvam-pace 1.05 --clip-fit natural --max-gap-seconds 1.0 --overwrite

$report = Get-ChildItem .\tts_outputs\*\sarvam\timing_report.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python refine_hindi_timing.py $hindiTimeline.FullName $report.FullName --output-srt .\downloads\sample.hi.narration.srt
python tts_compare.py $hindiTimeline.FullName --provider sarvam --sarvam-pace 1.05 --clip-fit natural --max-gap-seconds 1.0 --overwrite
```

This groups caption fragments into complete sentences, translates them to Hindi
with Sarvam chat using timing budgets and emotion labels, speaks at natural TTS
speed, and caps generated silence between narration chunks.

Useful voice settings:

```powershell
python tts_compare.py $timeline.FullName --provider sarvam --sarvam-speaker ritu --sarvam-pace 1.05 --limit 10 --overwrite
python tts_compare.py $timeline.FullName --provider elevenlabs --elevenlabs-model eleven_v3 --elevenlabs-style 0.45 --limit 10 --overwrite
```

Sarvam defaults to `bulbul:v3`, Hindi `hi-IN`, and speaker `shubh`. ElevenLabs
requires a voice ID; pick a Hindi/Desi voice from your ElevenLabs voice library
and pass it with `--elevenlabs-voice-id` or `ELEVENLABS_VOICE_ID`.

## Free TTS: Edge TTS

Those two links are Edge TTS frontends. They are useful for quick manual testing,
but this project can use the same free Edge TTS voices locally and keep your
caption timeline synced.

```powershell
pip install -r requirements.txt
$timeline = Get-ChildItem .\downloads\*.paraphrased.timeline.json | Select-Object -First 1
python tts_compare.py $timeline.FullName --provider edge --limit 10
```

Try both Hindi voices:

```powershell
python tts_compare.py $timeline.FullName --provider edge --edge-voice hi-IN-SwaraNeural --edge-rate +8% --limit 10 --overwrite
python tts_compare.py $timeline.FullName --provider edge --edge-voice hi-IN-MadhurNeural --edge-rate +8% --limit 10 --overwrite
```

Output:

- `tts_outputs/.../edge/edge.aligned.mp3`
- `tts_outputs/.../edge/clips/`
- `tts_outputs/.../comparison.html`

## One-Command YouTube to Hindi/Hinglish Dub

This is the end-to-end path:

```powershell
python dub_youtube_hindi.py "https://www.youtube.com/watch?v=VIDEO_ID" --tts-provider edge --limit 10 --overwrite --open-output
```

For the full video, remove `--limit 10`:

```powershell
python dub_youtube_hindi.py "https://www.youtube.com/watch?v=VIDEO_ID" --tts-provider edge --overwrite
```

Pipeline:

- `yt-dlp` downloads the MP4 and source captions.
- If captions are missing, `--whisper-fallback` can transcribe with faster-whisper.
- `prepare_hindi_narration.py` groups captions into complete thought chunks.
- Sarvam chat model `sarvam-m` rewrites each chunk into casual Hindi/Hinglish while preserving meaning, tense, and timing budget. You can also use local Ollama with `--text-engine ollama`.
- A curation pass then simplifies and fact-checks the Hinglish script before audio. It can use Sarvam or local Ollama.
- Edge TTS speaks the adapted Hindi/Hinglish chunks by default. Sarvam or ElevenLabs can be selected with `--tts-provider`.
- `ffmpeg` muxes the generated Hindi audio back onto the video.

Default style is bol-chaal Hinglish, auto genre/tense, free Edge TTS voice
`hi-IN-SwaraNeural` at rate `+8%`, no clip stretching, and max generated
silence `1.0s`.

Genre profiles control tone, vocabulary, and tense:

```powershell
python dub_youtube_hindi.py "https://www.youtube.com/watch?v=VIDEO_ID" --genre movie-recap --tts-provider edge --limit 10 --overwrite
python dub_youtube_hindi.py "https://www.youtube.com/watch?v=VIDEO_ID" --genre tutorial --narration-tense auto --tts-provider edge --limit 10 --overwrite
python dub_youtube_hindi.py "https://www.youtube.com/watch?v=VIDEO_ID" --genre news --tts-provider edge --limit 10 --overwrite
```

Available genres: `auto`, `movie-recap`, `explainer`, `tutorial`, `news`,
`gaming`, `podcast`.

When Sarvam chat credits are unavailable, use a local Ollama model for both
script drafting and curation:

```powershell
ollama pull llama3.1
python dub_youtube_hindi.py "https://www.youtube.com/watch?v=VIDEO_ID" --text-engine ollama --ollama-model llama3.1 --curation-provider ollama --tts-provider edge --limit 10 --overwrite
```

The run writes:

- `downloads/...hi.narration.timeline.json`
- `downloads/...hi.narration.srt`
- `dub_outputs/.../edge/edge.aligned.mp3`
- `dub_outputs/.../*.hi-hinglish-dub.mp4`
- `dub_outputs/.../dub_run_manifest.json`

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
