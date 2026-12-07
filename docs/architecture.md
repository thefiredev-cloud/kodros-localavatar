# How LocalAvatar works

LocalAvatar turns one photo and a script into a captioned talking-head MP4 on your own machine. The photo and the audio never leave the computer.

```mermaid
flowchart LR
  subgraph b0["Your machine, no network after setup"]
    ui["Web UI or CLI<br/>127.0.0.1:8870, jobs in 0700 folders"]
    pipeline["Pipeline<br/>make(): split, voice, animate, render"]
    gpu["GPU check<br/>real CUDA context or fail in a second"]
    tts["Kokoro TTS<br/>CPU on purpose, cached per sentence"]
    engine["SadTalker engine<br/>own venv (torch 2.1), one stage at a time"]
    gfpgan["GFPGAN face restore<br/>optional, quality best"]
    render["ffmpeg render<br/>fit to aspect, captions, loudnorm"]
    weights[("Pinned weights<br/>SadTalker, GFPGAN, Kokoro on local disk")]
    out[("MP4 and JSON<br/>video plus manifest on local disk")]
  end
  input["Photo and script<br/>or your own audio"]
  input -->|"upload or path"| ui
  ui ==>|"one job"| pipeline
  gpu -->|"CUDA ok or clear error"| pipeline
  pipeline ==>|"sentences"| tts
  tts ==>|"narration with timing"| engine
  engine -.->|"frames"| gfpgan
  gfpgan ==>|"restored frames"| render
  weights -->|"load"| engine
  render ==>|"write"| out
```

## 1. One job in

`localavatar make` on the CLI or the web UI on `127.0.0.1:8870`. The UI binds loopback only, rejects foreign `Host` and `Origin` headers, and keeps each job in a `0700` folder with its photo, script, `job.json` and outputs.

Source: `localavatar/cli.py`, `localavatar/webui.py`.

## 2. Check the GPU first

Before any GPU work, `gpu.py` tries to create a real CUDA context in a subprocess. If that fails, the job stops in about a second with a clear message. `--cpu` skips the GPU.

Source: `localavatar/gpu.py`, `localavatar/pipeline.py`.

## 3. Voice the script

`script.py` splits the text into sentence-sized chunks. `tts.py` voices each chunk with Kokoro on the CPU, on purpose, so the GPU stays free for animation. Narration is cached by text, voice and speed. Your own recording can replace it.

Source: `localavatar/script.py`, `localavatar/tts.py`.

## 4. Animate the face

`animate.py` runs SadTalker in its own virtual environment (torch 2.1, older NumPy) through `engine_run.py`, one stage at a time, with the audio driving expression and pose. GFPGAN restores face detail on every frame when quality is `best`.

Source: `localavatar/animate.py`, `localavatar/engine_run.py`.

## 5. Render

`render.py` pads or trims so the video ends with the audio, fits the aspect ratio, burns captions and normalizes loudness in one ffmpeg pass. The output is `video.mp4` plus a JSON manifest.

Source: `localavatar/render.py`, `localavatar/captions.py`.

## Models and network

`localavatar setup` downloads pinned SadTalker source and weights once. Kokoro files live in `~/.local/share/kokoro`. After that, no network. No language model is involved.

Source: `scripts/setup_models.py`, `localavatar/models.py`.
