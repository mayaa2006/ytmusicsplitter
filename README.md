# ytsplit: download anything, split it into stems

`ytsplit` is a bulk downloader and stem splitter. You give it videos or music from YouTube,
YouTube Music, SoundCloud, Bandcamp, Vimeo, TikTok, X, Twitch, Mixcloud, Bilibili and the
[1000+ other sites yt-dlp supports](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md).
It downloads the best audio available and splits it into separate tracks with free, open-weight
models:

| What you get | How | Model (default `balanced` quality) |
|---|---|---|
| **vocals** + **instrumental** | always | BS-RoFormer (viperx, 12.97 SDR) · `best`: BS-RoFormer Resurrection + Mel-RoFormer Big Beta 6X ensemble |
| **drums, bass, guitar, piano, other** | `--instruments` | BS-RoFormer SW 6-stem · `fast`: Demucs v4 `htdemucs_6s` |
| **kick, snare, toms, hi-hat, ride, crash** | `--drums` | MDX23C DrumSep |
| **woodwinds** | `--woodwinds` | UVR HP-Wind |
| **synth, piano, organ, strings, violin, cello, brass, trumpet, sax, flute, harp, banjo, …** (41 instruments) | `--instrument synth,piano,strings` | MVSep Mega 53 Stems single-instrument BS-RoFormers (ZFTurbo); free, no login |
| any other sound you can describe | `--extra "tabla"` | Meta SAM-Audio (text-prompted; optional, gated download) |
| **lead vocal** vs **backing vocals** | `--lead-backing` | Mel-RoFormer Karaoke (becruily) · `best`: 3-model karaoke ensemble |
| **male** vs **female** voices | `--gender` | BS-RoFormer Male/Female |
| **speaker 1 / speaker 2**: two overlapping voices (duets, crosstalk) | `--speakers` | MossFormer2 (ClearerVoice-Studio) |
| **one track per speaker** (podcasts, interviews, any number of speakers) | `--diarize` | pyannote speaker-diarization-community-1 |
| **a voice you describe**, e.g. "female singing", "man speaking", "child" | `--voice-prompt "…"` | SAM-Audio |
| dry (reverb-free) vocal | `--dereverb` | Mel-RoFormer De-Reverb (anvuew) |

Run `ytsplit models` to see every model used at each quality level. You can swap in any of the
170+ models audio-separator ships with using `--model STAGE=FILENAME`.

## Desktop app (Windows)

The easiest way in: a normal Windows program with a window. You don't need Python.

1. Download **ytsplit-windows-gpu** from the latest successful
   [Build Windows app](../../actions/workflows/build-windows.yml) run (Artifacts section, at the
   bottom of the run page), or build it yourself by double-clicking `build_windows.bat`.
2. Unzip it anywhere and double-click **`ytsplit.exe`**.
3. Search YouTube (or SoundCloud), or paste links, or drag files onto the window. Tick the
   splits you want and press **Start**.

By default every song is split into two tracks, **vocals** and **music**. Tick boxes to add
instruments, drum-kit pieces, lead/backing vocals, male/female voices and more. The app
remembers your choices.

You never need to sign in to anything. ffmpeg and the JavaScript runtime YouTube now requires
(deno) are bundled. If a site does show a "confirm you're not a bot" check, the app quietly
retries using the cookies your browser already has (Firefox works best). DRM-protected,
private and members-only content can't be downloaded, and the app says so plainly.

The app is built for NVIDIA GPUs (CUDA 12.8: GTX 10-series through RTX 50-series) and falls
back to the CPU if there isn't one. The first run downloads the models (0.6–1.5 GB depending
on the options) into `%LOCALAPPDATA%\ytsplit\models`.

On Linux or macOS, run the same app from source with `pip install -e ".[gui]"` and then
`ytsplit-gui`.

## Rebuilding a project's source files (Mixcraft or a list of names)

If you have a project that uses split files named like
`1_The Weeknd - Blinding Lights (Lyrics)_(Vocals).wav`, ytsplit can make them all again and save each
one under exactly that name:

- **App:** open the **Project / list** tab, then **Open project or list…** (or drag the file onto
  the window). Check any songs marked **?**, then press **Make files**.
- **Command line:** `ytsplit project "blinding lights mashup.mx9"` (with the Windows app:
  `ytsplit.exe --cli project ...`).

What it reads:

| Input | What you get |
|---|---|
| Mixcraft project (`.mx9`) | Every audio file the project uses, **with the exact length of each file**, plus the folder the project expects them in |
| `.txt`, one file name per line | The names; optionally add ` \| <YouTube link>` to pin a video and/or ` \| 3:19.041` for the length |
| `.json` written by ytsplit | Your earlier matches, which you can edit by hand (`url`, `"pinned": true`) |

How it works:

- **Names.** The part before `_(Vocals)` is the source title. Tags added by YouTube-to-MP3 sites
  (`yt1z.net - `, `(320 KBps)`, `(youtube)`) are removed before searching, and characters those
  sites dropped are put back (`F ck` → `F*ck`, `Director s` → `Director's`, `Florence The Machine`
  → `Florence + The Machine`). The saved file keeps your exact original name.
- **Stems.** These come from the name: Vocals, Instrumental, Drums, Bass, Guitar, Piano, Other,
  Kick/Snare/…, Lead/Backing Vocals, Male/Female, any instrument from `ytsplit models` (Synth,
  Strings, Organ…). Only the splits a song needs are run. Vocals and Instrumental of the same song
  share one download.
- **Matching by length.** YouTube has many uploads of a song with different intros. When the
  length is known, the result **with the same length (±1.5 s)** is picked, so your clips stay in
  time. Covers, live versions, sped-up versions and the like are never picked automatically unless
  your name asks for them. Songs with no same-length upload are marked **?** and left for you to
  choose (`--accept-closest` on the command line takes the closest).
- **After downloading,** the real length is checked against the project's. Anything more than
  0.25 s off is reported.
- **Output.** Files go into the project's own folder (e.g. `D:\mashup\source`) if it exists on
  this PC, so Mixcraft finds them straight away. Otherwise they go next to the project (`-o` to
  choose). Existing files are skipped. Matches are saved to `ytsplit-matches.json` in that folder
  and re-used next time. Anything not made is listed in `missing.txt` with the reason.

## Install

You need Python 3.10+ (3.11+ for SAM-Audio) and **ffmpeg** on your PATH. An NVIDIA GPU (CUDA)
or Apple Silicon (MPS) is strongly recommended. Everything also runs on CPU, just slowly.

```bash
git clone https://github.com/mayaa2006/ytmusicsplitter && cd ytmusicsplitter
python -m venv .venv && source .venv/bin/activate

# 1. PyTorch: pick the build for your hardware from https://pytorch.org/get-started/locally/
#    (install torch, torchvision and torchaudio together so their versions match)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128   # NVIDIA example

# 2. ytsplit + the stem models. Use [gpu] with CUDA, [cpu] otherwise (incl. Apple Silicon)
pip install -e ".[gpu]"
```

Optional extras:

```bash
# Voice separation (--speakers)
pip install clearvoice

# Speaker diarization (--diarize). Accept the model terms at
# https://huggingface.co/pyannote/speaker-diarization-community-1, then set HF_TOKEN.
pip install pyannote.audio

# Text-prompted stems (--extra / --voice-prompt), Python 3.11+, GPU recommended.
# Request access at https://huggingface.co/facebook/sam-audio-large (and -small), then `hf auth login`.
pip install git+https://github.com/facebookresearch/sam-audio
```

> `clearvoice` pins older `numpy` / `rotary-embedding-torch` versions than audio-separator
> wants, and pip will warn about it. If anything breaks, give clearvoice its own virtualenv.

Model weights download automatically the first time each model is used. They're cached in
`~/.cache/ytsplit/models`; change that with `--model-dir` or `YTSPLIT_MODEL_DIR`.

## Usage

```bash
# vocals + instrumental
ytsplit "https://www.youtube.com/watch?v=XXXXXXXXXXX"

# full instrument split, including the drum kit
ytsplit URL --instruments --drums

# everything: instruments, drum kit, lead/backing, male/female, plus synth/strings/brass/organ
ytsplit URL --all --instrument synth,strings,brass,organ

# a whole playlist / album / channel at the highest quality, as WAV
ytsplit "https://www.youtube.com/playlist?list=..." -q best --instruments -f wav

# batch mode: a text file of URLs (one per line, # for comments), plus local files and folders
ytsplit urls.txt ~/Music/live-sets/ concert.mp4 --instruments

# separate the voices in a podcast or interview
ytsplit PODCAST_URL --diarize --num-speakers 3

# a duet: lead/backing, male/female, and a neural split of the two singers
ytsplit URL --voices --speakers

# YouTube search
ytsplit "ytsearch3:artist name live" --instruments

# just download the audio, no separation
ytsplit download PLAYLIST_URL -j 6
```

### Output layout

```
output/
  Artist - Title [videoid]/
    vocals.flac
    instrumental.flac
    instruments/  drums  bass  guitar  piano  other  woodwinds
    drums/        kick  snare  toms  hihat  ride  crash
    extra/        synth  piano  strings  brass ...   (--instrument / "More instruments")
    voices/       lead_vocals  backing_vocals  male_vocals  female_vocals
                  speaker_1  speaker_2  diarized_speaker_1..N  vocals_dry ...
    manifest.json       source, metadata, models and options used
  failed.txt            inputs that failed (pass it straight back to ytsplit to retry)
```

Each stem is tagged with the track's title, artist and album. Stems that come out silent
(say, no piano in the song) are dropped unless you pass `--keep-silent`.

### Bulk-run behaviour

- **Pipelined.** Downloads run in parallel (`-j`, default 3) while the GPU separates whatever
  has already arrived.
- **Resumable.** Items that are already finished with the same options are skipped, so you can
  re-run the same command after an interruption. `--force` re-processes them. For yt-dlp's own
  archive file, use `--archive archive.txt`.
- **Fault tolerant.** If one item fails, the run carries on. Failures are listed at the end and
  written to `output/failed.txt`.
- Models stay loaded between tracks, so a 200-song playlist doesn't reload the weights 200 times.
- Downloads are cached in `./downloads`. `--delete-downloads` removes each one once it has been
  processed.

### Quality levels (`-q`)

| level | idea | rough speed for a 4-minute song, vocals + instruments |
|---|---|---|
| `fast` | MDX-Net vocals, Demucs 6-stem | ~1 min on CPU, seconds on GPU |
| `balanced` (default) | one state-of-the-art RoFormer per stage | ~15–30 s on a modern GPU; slow on CPU |
| `best` | multi-model ensembles (vocals, karaoke) and SAM-Audio large | about 2–3× `balanced` |

### YouTube tips

If YouTube answers with "Sign in to confirm you're not a bot" or HTTP 403:

- keep yt-dlp up to date: `pip install -U yt-dlp`. YouTube changes often.
- pass your browser cookies: `--cookies-from-browser firefox` (or chrome, edge, safari,
  brave), or `--cookies cookies.txt`.
- install a JavaScript runtime (e.g. `deno`) and see the yt-dlp wiki on PO tokens.

## Notes

- **Synths, strings, brass and other instruments.** `--instrument` (the app's "More instruments"
  picker) uses the single-instrument models from ZFTurbo's public "MVSep Mega 53 Stems" release.
  Each instrument downloads once (~78 MB). It runs on the leftover audio that can actually contain
  it (e.g. strings and brass on the 6-stem "other", with guitar/piano/drums/bass already removed;
  guitar types on the guitar stem), so the app also does the 6-stem split for routing. They are a first
  version: good, but individual stems can be weaker than the dedicated drums/bass/guitar models,
  and different instruments may both claim the same sound (e.g. a string-like synth pad).
- **Anything else.** `--extra` uses SAM-Audio, which isolates whatever you describe in text
  ("tabla", "steel drums"). Its weights are gated on Hugging Face, so it's optional and not in
  the Windows app.
- **Choosing a voice-splitting mode.** `--lead-backing` and `--gender` are music models and
  work best on singing. `--speakers` handles two voices that overlap; it works at 16 kHz and is
  aimed at speech. `--diarize` handles any number of speakers taking turns and keeps full
  quality. `--voice-prompt` covers anything you can describe.
- **Copyright.** Download and separate only content you have the rights to use, and follow the
  terms of service of the sites you download from.

## Credits

Built on [yt-dlp](https://github.com/yt-dlp/yt-dlp),
[python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) and the UVR
model community (viperx, KimberleyJensen, unwa, Gabox, becruily, aufr33, jarredou, anvuew and
others), [Demucs](https://github.com/facebookresearch/demucs),
[SAM-Audio](https://github.com/facebookresearch/sam-audio),
[ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) and
[pyannote.audio](https://github.com/pyannote/pyannote-audio). Each model keeps its own licence;
check them before commercial use.
