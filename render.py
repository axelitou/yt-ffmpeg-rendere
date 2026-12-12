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


def silences(audio, noise="-38dB", d=0.12):
    """Intervalos de silencio reales del audio (inicio, fin) segun ffmpeg silencedetect."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", audio, "-af", f"silencedetect=noise={noise}:d={d}", "-f", "null", "-"],
                       capture_output=True, text=True)
    out, st = [], None
    for line in r.stderr.splitlines():
        if "silence_start:" in line:
            st = float(line.split("silence_start:")[1].split()[0])
        elif "silence_end:" in line and st is not None:
            out.append((st, float(line.split("silence_end:")[1].split()[0])))
            st = None
    return out


def snap_to_speech(times, sil):
    """Whisper suele poner el inicio de la primera palabra de una frase dentro de la pausa previa.
    Si un inicio cae dentro de un silencio, se mueve al final de ese silencio (donde empieza la voz);
    si un final cae dentro de un silencio, se mueve al inicio del silencio."""
    import bisect
    starts = [a for a, _ in sil]
    res = []
    for s, e in times:
        i = bisect.bisect_right(starts, s) - 1
        if i >= 0 and sil[i][0] <= s < sil[i][1] - 0.03:
            s = sil[i][1]
        j = bisect.bisect_right(starts, e) - 1
        if j >= 0 and sil[j][0] < e < sil[j][1] and sil[j][0] > s:
            e = sil[j][0]
        e = max(e, s + 0.08)
        res.append((s, e))
    last = 0.0
    fixed = []
    for s, e in res:
        s = max(s, last)
        e = max(e, s + 0.05)
        fixed.append((s, e))
        last = s
    return fixed


def anchored_times(words, audio, audio_dur):
    """Sincronia por oraciones, sin depender de Whisper: edge-tts deja ~1 s de silencio entre oraciones.
    Si el numero de tramos de voz (separados por silencios largos) coincide con el de oraciones del guion,
    cada oracion queda anclada a su tramo real y las palabras se reparten dentro de el segun su longitud
    (con peso extra tras comas). Devuelve None si no coinciden y se usa el metodo con Whisper."""
    n = len(words)
    sent, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        if re.search(r"[.!?\u2026][\"'\u201d\u00bb)\]]*$", w):
            sent.append(cur)
            cur = []
    if cur:
        sent.append(cur)
    sil = silences(audio, noise="-38dB", d=0.6)
    segs, t = [], 0.0
    for a, b in sil:
        if a - t >= 0.15:
            segs.append((t, a))
        t = max(t, b)
    if audio_dur - t >= 0.15:
        segs.append((t, audio_dur))
    print(f"Anclaje por oraciones: {len(sent)} oraciones vs {len(segs)} tramos de voz")
    if len(sent) != len(segs) or not sent:
        return None
    out = [None] * n
    for idx, (a, b) in zip(sent, segs):
        wts = []
        for i in idx:
            w = words[i]
            wt = len(norm(w)) + 1.0
            if w.endswith((",", ";", ":")):
                wt += 3.0
            wts.append(wt)
        tot = sum(wts)
        pos = a
        for i, wt in zip(idx, wts):
            dur = (b - a) * wt / tot
            out[i] = (pos, pos + dur * 0.96)
            pos += dur
    return out


# ---------- ASS ----------
def ass_time(t):
    t = max(t, 0)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{(cs // 6000) % 60:02d}:{(cs // 100) % 60:02d}.{cs % 100:02d}"


def ass_escape(w):
    return w.replace("\\", "").replace("{", "(").replace("}", ")")


def build_ass(words, times, audio_dur):
    """Subtitulos cineticos estilo TikTok motivacional: frases de 2-4 palabras apiladas,
    cada linea de distinto tamano/fuente; la ultima (la mas grande) en condensada. Cada linea
    aparece cuando se dice su primera palabra y toda la frase desaparece junta."""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Small,Montserrat,90,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,6,2,5,40,40,0,1
Style: Big,Montserrat,200,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,2,0,1,8,3,5,40,40,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    sizes_cycle = [3, 2, 4, 3, 2, 3]
    phrases, i, c = [], 0, 0
    n = len(words)
    while i < n:
        k = min(sizes_cycle[c % len(sizes_cycle)], n - i)
        if n - (i + k) == 1:  # evitar frase final de 1 palabra suelta
            k += 1
        phrases.append(list(range(i, i + k)))
        i += k
        c += 1
    out = []
    for pi, idx in enumerate(phrases):
        w = [ass_escape(words[j]).upper() for j in idx]
        # reparte en lineas: la ultima palabra sola en grande; las demas arriba
        if len(w) == 2:
            lines = [([0], 100, "Small"), ([1], 200, "Big")]
        elif len(w) == 3:
            lines = [([0], 90, "Small"), ([1], 125, "Small"), ([2], 210, "Big")]
        else:
            lines = [([0], 90, "Small"), ([1, 2], 120, "Small"), ([3] + list(range(4, len(w))), 205, "Big")]
        fitted = []
        for ws, size, st in lines:
            text = " ".join(w[x] for x in ws)
            fac = 0.80 if st == "Big" else 0.74
            size = int(min(size, 1750 / max(1, len(text) * fac)))
            fitted.append((text, size, st))
        gap = 14
        total = sum(sz for _, sz, _ in fitted) + gap * (len(fitted) - 1)
        y = H / 2 - total / 2
        phrase_end = min(times[idx[-1]][1] + 0.3, audio_dur)
        if pi + 1 < len(phrases):
            phrase_end = min(phrase_end, max(times[phrases[pi + 1][0]][0], times[idx[-1]][1]))
        accent = "&H00E6A0C8&" if pi % 3 == 2 else "&H00FFFFFF&"
        for li, (text, size, st) in enumerate(fitted):
            first_word = lines[li][0][0]
            start = times[idx[first_word]][0]
            end = max(phrase_end, start + 0.1)
            cy = y + size / 2
            y += size + gap
            col = accent if st == "Big" else "&H00FFFFFF&"
            tag = (f"{{\\an5\\pos({W//2},{int(cy)})\\fs{size}\\c{col}"
                   f"\\fscx85\\fscy85\\fad(70,0)\\t(0,140,\\fscx100\\fscy100)}}")
            out.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},{st},,0,0,0,,{tag}{text}")
    return header + "\n".join(out) + "\n"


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
        segs, _ = model.transcribe(audio, language="es", word_timestamps=True, vad_filter=False, condition_on_previous_text=False, beam_size=5)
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

    times = anchored_times(words, audio, adur)
    if times is None:
        times = align(words, whisper_words(audio, work), adur)
        times = snap_to_speech(times, silences(audio))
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
