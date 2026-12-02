# localscribe

localscribe turns a video or audio file into a transcript that a language model can read. The transcript has:

- each word with its start time, its end time, and a confidence value,
- the speaker of each word, with a name when the tool knows the voice,
- for a video, screen captures at the moments that matter, placed in the text where they were on screen.

Everything runs on your Mac. No audio, video, or text goes to a cloud service.

A local text model can then clean up the transcript, or write a summary and a list of action items. You write these tasks as prompts in the settings file.

```markdown
**Samantha** [00:00:11] So if you

![00:00:12 scene](frames/00-00-12_scene.jpg)

[00:00:12] look at this chart, revenue doubled in the third quarter compared with last year.

**Daniel** [00:00:17] That is a big jump. Which region drove that growth?
```

## Requirements

- A Mac with Apple Silicon (M1 or newer). The speech models use [MLX](https://github.com/ml-explore/mlx), which runs only on Apple Silicon.
- [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 and all packages.
- About 5 GB of disk space: 3.5 GB for the default models and 1 GB for the Python packages.

You do not need to install ffmpeg. The tool uses the ffmpeg binary of the `imageio-ffmpeg` package. If ffmpeg is on your PATH, the tool uses that one.

## Install and first run

1. Clone the repo and install the packages:

   ```bash
   git clone https://github.com/ChuckJonas/localscribe.git && cd localscribe && uv sync
   ```

2. Check the setup:

   ```bash
   uv run localscribe doctor
   ```

   `doctor` shows each model as "found" with its folder, or as "missing".

3. If you already have models on disk, tell the tool where they are. Refer to [Use the models that you already have](#use-the-models-that-you-already-have). Then run `doctor` again.

4. Download the models that are still missing:

   ```bash
   uv run localscribe models pull
   ```

5. Run the tool on a video or audio file:

   ```bash
   uv run localscribe talk.mp4
   ```

   The output goes to the folder `talk/` in the current folder.

   The tool reads any file that ffmpeg reads, for example MP4, MOV, MKV, MP3, M4A, WAV, and FLAC. An audio file gets no screen captures.

To make a test video with two speakers and three slides, run `uv run python scripts/make_sample.py`. The script uses the macOS `say` command.

## Use the models that you already have

The tool downloads a model only when it does not find that model on disk. It looks in two places:

1. A folder that you set in `[models.paths]` in a config file.
2. The Hugging Face cache. The standard `HF_HOME` and `HF_HUB_CACHE` variables set its location.

Make a user config file:

```bash
uv run localscribe config init
```

The file is `~/.config/localscribe/config.toml`. For example:

```toml
[cache]
hf_home = "/Volumes/models/huggingface"   # the cache that other tools already use
offline = true                            # never download; a missing model is an error

[models.paths]
nemotron = "/path/to/Nemotron-3-Diarization"
```

The tool reads its settings in this order. A later item wins over an earlier item:

1. The defaults.
2. The user file `~/.config/localscribe/config.toml`.
3. The project file `./localscribe.toml`.
4. The file in the `LOCALSCRIBE_CONFIG` variable.
5. The environment variables `HF_HOME`, `HF_HUB_CACHE`, and `LOCALSCRIBE_OFFLINE`.
6. The CLI flags, for example `--hf-home`, `--offline`, and `--stt`.

To see the settings in use and the files that they come from, run `uv run localscribe config show`.

## Commands

| Command | What it does |
|---|---|
| `localscribe FILE` | Runs all steps on a video or audio file. This is the same as `localscribe run FILE`. |
| `localscribe live` | Records from an input device and writes the transcript while people speak. |
| `localscribe rename OUT 1=Alice 2=Bob --remember` | Names speakers, writes the output files again, and saves voice prints. |
| `localscribe task OUT summary actions` | Runs tasks with a local text model. See [Tasks](#tasks). |
| `localscribe task --list` | Lists the tasks, their output files, and their models. |
| `localscribe voices list` | Lists the people with a voice print. |
| `localscribe voices add NAME FILE` | Makes a voice sample from a file with one speaker. |
| `localscribe voices remove NAME` | Removes the voice print of a person. |
| `localscribe models list` | Lists the models, their licenses, and their folders. |
| `localscribe models pull [NAME ...]` | Downloads the missing models. |
| `localscribe doctor` | Checks the platform, ffmpeg, the packages, the models, and the settings. |
| `localscribe config show` | Shows the settings in use. |
| `localscribe config init [--project]` | Writes an example config file. |

Each step also has its own command: `extract`, `transcribe`, `diarize`, `join`, `frames`, and `write`. Use them to run one step again. For example, `localscribe frames talk/ --frames interval --every 20` takes new frames, and `localscribe write talk/` writes the output files again.

Run `localscribe COMMAND --help` for all options.

## Pipeline

![The localscribe pipeline: extract, transcribe and diarize in parallel, join, frames, write, and optional tasks](docs/pipeline.svg)

| Step | What it does |
|---|---|
| 1. extract | ffmpeg writes the audio as 16 kHz mono WAV and reads the duration and the frame rate. |
| 2. transcribe | The speech model writes the words with times and confidence values. |
| 3. diarize | The diarization model writes the speaker turns. It runs at the same time as step 2. |
| 4. join | Each word gets the speaker whose turns cover most of the word. Voice prints give names. |
| 5. frames | The tool picks the frame times, writes the images, and drops near-duplicates. |
| 6. write | The tool writes the output files. |
| 7. tasks | A local text model runs the tasks of `--tasks` or `[llm] after_run`. This step is optional. |

Each step saves its result in `OUT/.work/`. A new run reuses a saved result when the inputs of the step did not change. For example, a run with a new frame mode does not transcribe the audio again. Use `--fresh` to run every step again. The file `OUT/.work/log.jsonl` holds the run time of each step.

Long files do not need more memory. The speech model reads the audio in parts of about 10 minutes, each cut at a quiet moment. The diarization model reads it in chunks of 27 seconds and keeps a speaker cache, so the speaker numbers stay the same for the whole file.

Measured on one Apple Silicon Mac with the default models. The times on your Mac can be different:

| Audio | Time | Peak memory |
|---|---|---|
| 20 minutes | 22 s | 4.7 GB |
| 2 hours | 129 s | 5.0 GB |

The Whisper turbo weights alone take 1.6 GB.

Diarization means "who spoke when". The model finds the speaker turns from the audio. It does not know the names of the speakers.

## Speaker names

The diarization gives each speaker a number: Speaker 1, Speaker 2, and so on. A voice print gives a name to a speaker in each new file.

1. Run the tool on a recording. The transcript shows "Speaker 1" and "Speaker 2".
2. Name the speakers once:

   ```bash
   uv run localscribe rename talk/ 1=Alice 2=Bob --remember
   ```

   The tool writes the output files with the names. `--remember` saves a voice sample of each named speaker.
3. Run the tool on the next recording. The tool finds Alice and Bob from their voices. A new person stays "Speaker N" until you name that person.

Rules:

- Only a name that you give adds a voice sample. An automatic match never adds a sample. This rule prevents a wrong match from changing a print over time.
- Each `--remember` adds one sample to the print. Samples from different rooms and microphones make the matches better.
- A speaker with a score below the threshold stays "Speaker N". The JSON file shows the closest person and the score.
- A name that you give with `rename` always wins over a match from a voice print.
- `localscribe rename talk/ 2=` removes the name of speaker 2.

A voice sample is a list of 192 numbers from the SpeechBrain ECAPA model. The tool makes it from the parts of the speaker's turns where no other person talks. The tool does not keep the audio.

Voice prints identify real people. The tool keeps them outside the repo, in `~/.local/share/localscribe/voices/`. Change the folder with `--voices DIR` or `[voices] dir`. Get the consent of a person before you save a print of their voice.

## Live sessions

`localscribe live` records from an input device and prints each line of the transcript while people speak. Live sessions record audio only. They take no screen captures.

```bash
uv run localscribe live
```

1. The tool loads the models and prints "Listening".
2. Each line appears about 2 seconds after the speaker stops:

   ```
         Samantha  [00:00:00]  Welcome to the quarterly review. I'm Samantha, and I lead the analytics team.
           Daniel  [00:00:05]  And I'm Daniel. I run the sales team in Europe.
   ```

3. Press Ctrl+C to stop. Or use `--duration SECONDS`.
4. The tool runs the offline pipeline on the full recording. The result replaces the draft, because the offline models see the whole recording. Use `--no-final` to keep only the draft.

The output folder is `live-DATE-TIME/` in the current folder, or the folder in `--out`. It holds:

| File | Holds |
|---|---|
| `recording.wav` | All audio of the session, 16 kHz mono. |
| `transcript.live.md` | The draft that the session wrote while people spoke. |
| `transcript.md`, `.json`, `.srt`, `.vtt` | The result of the final pass. |

How a live session works:

- The streaming mode of the diarization model gives the speaker activity every 10 ms. The same activity shows where speech starts and stops.
- An utterance ends at a pause of 0.6 seconds (`[live] silence`). An utterance longer than 25 seconds is cut at its quietest moment.
- The speech model transcribes each utterance with the end of the text before it as context.
- A known voice gets its name when the speaker has 3 seconds of clean speech. Lines before that show "Speaker N".

### Input devices

```bash
uv run localscribe live --list-devices
```

```bash
uv run localscribe live --device "MacBook"
```

`--device` takes a part of the device name or its number. The default is the default input of the Mac.

macOS asks for the Microphone permission on the first run. The permission goes to the app that runs the command, for example Terminal or your editor. If the input stays silent, the tool shows a note. Then check System Settings > Privacy & Security > Microphone.

### Calls

A microphone records the people in the room. To record the other people on a video call, send the call audio to a virtual input device, for example [BlackHole](https://github.com/ExistentialAudio/BlackHole). Then select that device with `--device`. To record both your voice and the call, make an aggregate device in the Audio MIDI Setup app. Direct capture of the system audio is planned.

### Test without a microphone

`--input-file FILE` uses a file as the input, at the speed of speech. Add `--fast` to process it as fast as possible.

```bash
uv run localscribe live --input-file samples/demo.mp4
```

## Screen captures

| Mode | A frame is taken | Use for |
|---|---|---|
| `auto` (default) | at scene changes, speaker changes, and cue words, with a minimum gap (`--min-gap 5`) and a maximum gap (`--max-gap 120`) | most videos |
| `scene` | when the picture changes (`--scene 0.005`) | slides, screen recordings, demos |
| `transcript` | at each segment start, at each speaker change, and after cue words such as "look at" or "here" | talks where the speaker points at something |
| `interval` | every N seconds (`--every 30`) | a simple, predictable set |
| `times` | at given times (`--at 00:01:30,00:04:10`) | a known set of moments |
| `none` | never | audio only |

The scene detector compares small frames, two times per second. A scene change is a step where at least 0.5% of the pixels change, and at least two times the usual change of the last 10 seconds. The second rule ignores constant motion, such as a person who talks to the camera.

Deduplication compares each frame with the last kept frame. The tool drops the frame when less than 0.3% of the pixels changed (`--dedupe 0.003`). A slide with a new title stays. The same slide again does not.

When two frames are closer than the minimum gap, the tool keeps one. The order of preference is: `times`, `scene`, `cue`, `speaker`.

### Frame notes

A local vision model can write one line for each frame. Then a text-only model can follow the screen without the images. This is off by default.

```bash
uv run localscribe talk.mp4 --describe --describe-model qwen/qwen3.5-4b
```

The tool calls a server with the OpenAI chat completions API, for example [LM Studio](https://lmstudio.ai) (`http://localhost:1234/v1`, the default) or Ollama (`http://localhost:11434/v1`). Frame notes use the server of `[llm] endpoint`. To use a different server for frame notes only, set `[describe] endpoint`. `localscribe doctor` lists the models of the server.

## Tasks

A task is a prompt with a name. A local text model runs the prompt on a finished transcript and writes the answer to a file. The tool has three built-in tasks:

| Task | Output | What it does |
|---|---|---|
| `cleanup` | `transcript.clean.md`, `.srt`, `.vtt` | Corrects the words that the speech model heard wrong, the spelling of names, and the punctuation. Removes filler words. The times and the speakers stay. |
| `summary` | `summary.md` | Writes what the recording is about, the main points, and the decisions. |
| `actions` | `actions.md` | Lists the action items with the owner, the due date, and the time in the transcript. |

### Set up the model server

The tool calls a server with the OpenAI chat completions API. [LM Studio](https://lmstudio.ai) is the default (`http://localhost:1234/v1`). Ollama (`http://localhost:11434/v1`), llama.cpp, and `mlx_lm.server` also work.

1. Load a text model in LM Studio and start its server.
2. Set the model in the settings file:

   ```toml
   [llm]
   model = "qwen/qwen3-32b"
   context_tokens = 32000
   ```

3. Run `localscribe doctor`. It shows the models of the server. With LM Studio, it also shows the context length of the loaded model.

When the server is on your Mac, the text does not leave your Mac. When you set a remote server, the transcript goes to that server.

### Run tasks

Run tasks on an output folder:

```bash
uv run localscribe task talk/ cleanup summary actions
```

Or run them at the end of each run and each live session:

```bash
uv run localscribe talk.mp4 --tasks cleanup,summary,actions
```

To run tasks after each run by default, set `[llm] after_run = ["cleanup", "summary"]`. Use `--no-tasks` to skip them one time.

The tasks run in the given order. Put `cleanup` first. The tasks after it then read the clean text.

### Give context

Notes about the recording help the model. Give the subject, the names of the people, and the terms that the speech model can get wrong:

```bash
uv run localscribe task talk/ cleanup summary --context "Weekly sync of the web team. Priya leads the team."
uv run localscribe task talk/ summary --context @agenda.md
```

The output folder keeps the notes in `.work/context.txt`. Later tasks on the same folder use them, so give them one time only. The glossary of `[transcribe] vocab` also goes to the model.

### Make your own tasks

Add a table `[tasks.NAME]` to the settings file. A table with the name of a built-in task changes that task.

```toml
[tasks.questions]
prompt = """
List the open questions of this meeting. For each question, give the person who asked it.

Notes: {context}

{transcript}
"""
output = "questions.md"
model = "google/gemma-4-12b"     # optional: a different model for this task

[tasks.summary]
prompt_file = "~/.config/localscribe/prompts/summary.md"
```

| Key | Meaning |
|---|---|
| `prompt` | The prompt. |
| `prompt_file` | A file with the prompt. It replaces `prompt`. |
| `output` | The output file in the output folder. Default: `NAME.md`. |
| `model` | The model for this task. Default: `[llm] model`. |
| `kind` | `text` (default) or `cleanup`. |

A prompt can use these fields:

| Field | Value |
|---|---|
| `{transcript}` | The transcript, one line for each segment: `[00:04:10] Alice: text`. When a prompt has no `{transcript}`, the tool adds the transcript at the end. |
| `{context}` | The notes of `--context`. |
| `{speakers}` | The speaker names. |
| `{vocab}` | The glossary of `[transcribe] vocab`. |
| `{title}` | The name of the source file. |
| `{duration}` | The length of the recording, for example `00:41:10`. |
| `{date}` | The date of today. |

### Long transcripts

A transcript that is longer than half of `[llm] context_tokens` goes to the model in parts. The task runs on each part, and then one more request joins the results. Set `context_tokens` to the context length of the loaded model, or less.

The `cleanup` task always sends the transcript in batches of about 6,000 characters. Each batch also gets the last three lines of the batch before it.

### How cleanup keeps the times

The `cleanup` task sends numbered lines and asks for the same numbers back. Each clean line keeps the start time, the end time, and the speaker of its line. A clean word that matches an original word gets the times of that word, so the subtitles stay in time.

The tool compares each clean line with its original line. When the two lines have less than 60% of their words in common, the tool keeps the original line. Filler words and repeated words do not count in this check. This stops a model from adding text that nobody said. Change the limit with `[tasks.cleanup] min_similarity`. `OUT/.work/clean.json` shows the status of each line: `same`, `changed`, `rejected`, or `missing`.

The raw transcript does not change. When a new run changes the transcript, the old clean text no longer applies. Run the `cleanup` task again.

## Output files

| File | Holds |
|---|---|
| `transcript.md` | The transcript by speaker turn with `[00:04:10]` times, and each frame as an image link at its time. Give this file to a model. |
| `transcript.json` | The source facts, the models, the speakers and their match scores, the segments, the words (start, end, text, speaker, confidence), the speaker turns, and the frames (time, file, reason, note). |
| `transcript.srt`, `transcript.vtt` | Subtitles with speaker names. |
| `frames/` | The images, named by time and reason, for example `00-04-10_scene.jpg`. |
| `transcript.clean.md`, `.srt`, `.vtt` | The transcript after the `cleanup` task. |
| `summary.md`, `actions.md` | The results of the `summary` and `actions` tasks. Each task sets its own output file. |

In `transcript.md`, a word with a confidence below 0.35 has the mark `(?)`. Change the limit with `[transcribe] low_confidence`. The value 0 turns the mark off.

## Models

| Name | Kind | Hugging Face repo | License |
|---|---|---|---|
| `whisper-turbo` (default) | speech | `mlx-community/whisper-large-v3-turbo` | MIT |
| `whisper-large` | speech | `mlx-community/whisper-large-v3-mlx` | MIT |
| `parakeet` | speech | `mlx-community/parakeet-tdt-0.6b-v3` | CC-BY-4.0 |
| `nemotron` (default) | diarization, up to 8 speakers | `nvidia/Nemotron-3-Diarization` | OpenMDW-1.1 |
| `ecapa` | voice prints | `speechbrain/spkrec-ecapa-voxceleb` | Apache-2.0 |

- Whisper turbo is the default. It gives punctuation, casing, and a confidence for each word.
- Parakeet is about two times faster. It needs the optional install `uv sync --extra parakeet`. It has no prompt, so `--vocab` has no effect on it.
- No model needs a Hugging Face login token.

### Rare names and brands

Speech models often get rare names and brands wrong. Give the tool a word list:

```bash
uv run localscribe talk.mp4 --vocab "Acme, Kubernetes, Nemotron"
```

```bash
uv run localscribe talk.mp4 --vocab @words.txt
```

Whisper reads the list as earlier text, so these words become more likely. The `(?)` mark shows the words that the model was not sure about.

## Known limits

- The tool runs only on macOS with Apple Silicon.
- Overlapping speech can mix words between speakers. Diarization reduces this problem, but cannot remove it.
- The diarization model finds up to 8 speakers.
- pyannote is not supported yet.
- Live sessions record one input device. They cannot record the system audio directly yet.
- A task is only as good as its model. A small model can miss action items or change words. The cleanup check catches large changes, but not small ones.

## Development

Run the unit tests:

```bash
uv run pytest
```

Run the end-to-end test. It needs the models on disk:

```bash
uv run pytest -m models
```

The source is in `src/localscribe/`. Each module has one job:

| Module | Job |
|---|---|
| `cli.py` | The commands and the options. |
| `config.py` | The settings and their order of precedence. |
| `models.py` | The model list, and where each model is on disk. |
| `media.py` | Everything that runs ffmpeg, and the scene detector. |
| `stt.py`, `diarize.py` | The speech models and the diarization model. |
| `join.py` | The speaker of each word, and the segments. |
| `voices.py` | Voice prints and matching. |
| `frames.py`, `describe.py` | Frame times, deduplication, and frame notes. |
| `write.py` | The output files. |
| `pipeline.py` | The steps, and the reuse of saved results. |
| `live.py` | Live sessions: input devices, utterances, and the draft transcript. |
| `work.py` | The data types and the work folder. |

## License

MIT. The models have their own licenses. Refer to the table in [Models](#models).
