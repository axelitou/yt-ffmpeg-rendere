#!/usr/bin/env python3
"""Renderer: narración (edge-tts) + subtítulos palabra a palabra + clips sincronizados por escena.

Uso: python3 render.py work/payload.json work/
Payload: script_text, clips[urls], scenes[[clipIndex, wordCount], ...] (opcional)
Salida: work/video-final.mp4
"""
import difflib
import json
import os
import re
import subprocess
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor

W, H, FPS = 1920, 1080, 24
WORDS_PER_LINE = 3
MIN_SCENE = 1.0


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def norm(w):
    w = unicodedata.normalize("NFD", w.lower())
    w = "".join(c for c in w if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]", "", w)


def script_words(text):
    return [w for w in re.split(r"\s+", text.strip()) if norm(w)]


# ---------- alineación ----------
def align(script, spoken, audio_dur):
    """script: palabras del guion. spoken: [(palabra, start, end)] de Whisper.
    Devuelve [(start, end)] por cada palabra del guion."""
    n = len(script)
    if n == 0:
        return []
    starts = [None] * n
    ends = [None] * n
    if spoken:
        a = [norm(w) for w in script]
        b = [norm(w[0]) for w in spoken]
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    starts[i1 + k] = spoken[j1 + k][1]
                    ends[i1 + k] = spoken[j1 + k][2]
            elif tag == "replace" and (i2 - i1) == (j2 - j1):
                for k in range(i2 - i1):
                    starts[i1 + k] = spoken[j1 + k][1]
                    ends[i1 + k] = spoken[j1 + k][2]
    # interpolar huecos
    known = [i for i in range(n) if starts[i] is not None]
    if not known:
        step = audio_dur / n
        return [(i * step, (i + 1) * step) for i in range(n)]
    out = [None] * n
    for i in known:
        out[i] = (starts[i], ends[i])
    prev_t = 0.0
    i = 0
    while i < n:
        if out[i] is not None:
            prev_t = out[i][1]
            i += 1
            continue
        j = i
        while j < n and out[j] is None:
            j += 1
        next_t = out[j][0] if j < n else audio_dur
        next_t = max(next_t, prev_t)
        cnt = j - i
        step = (next_t - prev_t) / cnt
        for k in range(cnt):
            out[i + k] = (prev_t + k * step, prev_t + (k + 1) * step)
        prev_t = next_t
        i = j
    # monotonía
    last = 0.0
    fixed = []
    for s, e in out:
        s = max(s, last)
        e = max(e, s + 0.05)
        fixed.append((s, e))
        last = s
    return fixed


# ---------- ASS ----------
def ass_time(t):
    t = max(t, 0)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{(cs // 6000) % 60:02d}:{(cs // 100) % 60:02d}.{cs % 100:02d}"


def ass_escape(w):
    return w.replace("\\", "").replace("{", "(").replace("}", ")")


def build_ass(words, times, audio_dur):
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,120,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,9,3,5,160,160,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    for g in range(0, len(words), WORDS_PER_LINE):
        idx = list(range(g, min(g + WORDS_PER_LINE, len(words))))
        for pos, i in enumerate(idx):
            start = times[i][0]
            end = times[idx[pos + 1]][0] if pos + 1 < len(idx) else min(times[i][1] + 0.25, audio_dur)
            if pos + 1 == len(idx) and idx[-1] + 1 < len(words):
                end = min(end, max(times[idx[-1] + 1][0], times[i][1]))
            if end <= start:
                end = start + 0.05
            parts = []
            for k in idx:
                w = ass_escape(words[k]).upper()
                if k == i:
                    parts.append("{\\c&H00D7FF&\\fscx110\\fscy110}" + w + "{\\c&HFFFFFF&\\fscx100\\fscy100}")
                else:
                    parts.append(w)
            lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{' '.join(parts)}")
    return header + "\n".join(lines) + "\n"


# ---------- escenas ----------
def scene_plan(nwords, times, audio_dur, scenes):
    """scenes: [[clipIdx, wordCount]]. Devuelve [(clipIdx, start, dur)]."""
    total = sum(max(int(c), 0) for _, c in scenes) or 1
    plan = []
    acc = 0
    for clip, cnt in scenes:
        cnt = max(int(cnt), 0)
        a = min(int(round(acc / total * nwords)), nwords - 1)
        acc += cnt
        plan.append([clip, 0.0 if not plan else times[a][0], 0.0, a])
    # evita escenas vacías (mismo índice de palabra)
    for i, p in enumerate(plan):
        nxt = plan[i + 1][1] if i + 1 < len(plan) else audio_dur
        p[2] = max(nxt - p[1], 0)
    merged = []
    for clip, start, dur, _ in plan:
        if merged and dur < MIN_SCENE:
            # absorber en la escena anterior
            merged[-1][2] += dur
        else:
            merged.append([clip, start, dur])
    return [tuple(m) for m in merged]


def encode_scene(args):
    n, clip_path, dur, out = args
    vf = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS},format=yuv420p"
    sh(["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", "-1", "-i", clip_path, "-t", f"{dur:.3f}",
        "-vf", vf, "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-threads", "1", out])
    return out


def download(args):
    i, url, out = args
    url = url.strip().replace("https ://", "https://")
    for _ in range(3):
        r = subprocess.run(["curl", "-fsSL", "--retry", "2", url, "-o", out])
        if r.returncode == 0 and os.path.getsize(out) > 0:
            return i, out
    return i, None


def whisper_words(audio, work):
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel("base", device="cpu", compute_type="int8")
        segs, _ = model.transcribe(audio, language="es", word_timestamps=True, vad_filter=False)
        out = []
        for s in segs:
            for w in s.words or []:
                out.append((w.word.strip(), w.start, w.end))
        return out
    except Exception as e:  # noqa
        print("Whisper falló, se usa reparto proporcional:", e)
        return []


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def main(payload_path, work):
    p = json.load(open(payload_path, encoding="utf-8"))
    text = p.get("script_text", "")
    clips = p.get("clips") or []
    scenes = p.get("scenes")
    os.makedirs(f"{work}/clips", exist_ok=True)
    open(f"{work}/guion.txt", "w", encoding="utf-8").write(text)
    audio = f"{work}/audio.mp3"
    voice = p.get("voz") or "es-MX-JorgeNeural"
    rate = p.get("velocidad") or "-8%"
    pitch = p.get("tono") or "-6Hz"
    raw = f"{work}/audio_raw.mp3"
    sh(["edge-tts", "--voice", voice, f"--rate={rate}", f"--pitch={pitch}", "--file", f"{work}/guion.txt", "--write-media", raw])
    # tratamiento tipo "voz de cine": graves calidos, compresion suave y volumen parejo
    sh(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-af",
        "equalizer=f=110:t=q:w=1.2:g=4,equalizer=f=3500:t=q:w=1:g=1.5,acompressor=threshold=-20dB:ratio=3:attack=5:release=120,loudnorm=I=-16:TP=-1.5:LRA=9",
        "-ar", "44100", audio])
    adur = duration(audio)
    words = script_words(text)
    print(f"Audio {adur:.1f}s, {len(words)} palabras, {len(clips)} clips")

    times = align(words, whisper_words(audio, work), adur)
    open(f"{work}/subs.ass", "w", encoding="utf-8").write(build_ass(words, times, adur))

    final = f"{work}/video-final.mp4"
    if not scenes:  # compatibilidad con payload antiguo: concatenar clips en bucle
        scenes = [[i, max(len(words) // max(len(clips), 1), 1)] for i in range(len(clips))]
    plan = scene_plan(len(words), times, adur, scenes)
    print(f"{len(plan)} escenas")

    with ThreadPoolExecutor(4) as ex:
        dl = dict(ex.map(download, [(i, u, f"{work}/clips/raw{i:04d}.mp4") for i, u in enumerate(clips)]))
    ok = [i for i, v in dl.items() if v]
    if not ok:
        raise SystemExit("No se pudo descargar ningún clip")
    jobs = []
    for n, (ci, start, dur) in enumerate(plan):
        path = dl.get(ci) or dl[ok[n % len(ok)]]
        jobs.append((n, path, dur, f"{work}/clips/scene{n:04d}.mp4"))
    with ThreadPoolExecutor(4) as ex:
        outs = list(ex.map(encode_scene, jobs))
    with open(f"{work}/concat.txt", "w") as f:
        for o in outs:
            f.write(f"file '{os.path.abspath(o)}'\n")
    sh(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{work}/concat.txt",
        "-i", audio, "-vf", f"ass={work}/subs.ass", "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", final])
    print("Listo:", final, os.path.getsize(final))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
