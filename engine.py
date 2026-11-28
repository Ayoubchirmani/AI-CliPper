def generate(Video, Number_of_clips, Clip_duration, Video_type, Subtitles):
    assert Number_of_clips > 0
    import os, sys, json, subprocess, shutil
    import tempfile
    import torch
    DEVICE = "cpu"
    print("Device:", DEVICE, flush=True)
    
    
    work = tempfile.mkdtemp(prefix="clipper_")
    source = work + "/source.mp4"
    
    def run(args):
        p = subprocess.run(args, capture_output=True, text=True)
        if p.returncode:
            print(p.stdout, p.stderr)
            raise RuntimeError("Command failed; see details above")
    
    if not Video.strip():
        raise ValueError("Choose a video")
    elif Video.startswith("https://"):
        run([
            sys.executable, "-m", "yt_dlp",
            "--no-playlist", "-f", "bv*[height<=1080]+ba/b[height<=1080]/b",
            "--merge-output-format", "mp4",
            "-o", work + "/source.%(ext)s",
            Video
        ])
        import glob
        source = glob.glob(work + "/source.*")[0]
    else:
        source = Video
    
    assert os.path.isfile(source), "Video not found"
    
    audio = work + "/audio.wav"
    
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", source, "-vn", "-ac", "1",
        "-ar", "16000", "-c:a", "pcm_s16le", audio
    ])
    
    print("Analyzing video...", flush=True)
    
    script = '''
import sys, json
import torch
from faster_whisper import WhisperModel

gpu = False
model = WhisperModel(
    "base" if gpu else "tiny",
    device="cuda" if gpu else "cpu",
    compute_type="float16" if gpu else "int8"
)

from scipy.io import wavfile
import numpy as np
rate, samples = wavfile.read(sys.argv[1])
samples = samples.astype(np.float32) / 32768.0
segments, info = model.transcribe(
    samples, beam_size=1,
    vad_filter=True,
    word_timestamps=True
)

data = []
for s in segments:
    data.append({
        "start": s.start,
        "end": s.end,
        "text": s.text,
        "words": [
            [w.start, w.end, w.word]
            for w in (s.words or [])
        ]
    })

with open(sys.argv[2], "w") as f:
    json.dump(data, f)
'''
    
    transcript = work + "/transcript.json"
    
    run([
        sys.executable, "-c", __import__("textwrap").dedent(script),
        audio, transcript
    ])
    
    with open(transcript) as f:
        data = json.load(f)
    
    print("Speech segments:", len(data))
    
    import cv2, numpy as np, urllib.request, time
    from sentence_transformers import SentenceTransformer
    cap = cv2.VideoCapture(str(source))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert source_fps > 0
    p = subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=s=720x1280:r=24","-t","1","-c:v","h264_nvenc","-preset","p4","-f","null","-"],capture_output=True)
    encoder = "h264_nvenc" if p.returncode == 0 else "libx264"
    preset = "p4" if p.returncode == 0 else "fast"
    quality = ["-cq","21"] if p.returncode == 0 else ["-crf","21"]
    print("Encoder:", encoder, "FPS:", source_fps)
    model_path = work + "/face.onnx"
    
    if not os.path.isfile(model_path):
        urllib.request.urlretrieve(
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            model_path
        )
    
    detector = cv2.FaceDetectorYN.create(
        model_path, "", (320,320),
        0.65, 0.3, 5000
    )
    
    import cv2
    import numpy as np
    
    
    
    cap = cv2.VideoCapture(source)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    small_faces = 0
    large_faces = 0
    multiple_faces = 0
    checked = 0
    
    for pos in np.linspace(0, max(0,total-1), 30):
    
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
        ok, frame = cap.read()
    
        if not ok:
            continue
    
        h, w = frame.shape[:2]
        r = min(960/w, 960/h, 1)
    
        img = cv2.resize(frame, (int(w*r), int(h*r)))
    
        detector.setInputSize(
            (img.shape[1], img.shape[0])
        )
    
        _, faces = detector.detect(img)
        checked += 1
    
        if faces is None:
            continue
    
        if len(faces) >= 2:
            multiple_faces += 1
    
        face = max(faces, key=lambda f:f[2]*f[3])
    
        x,y,fw,fh = face[:4]
    
        area = fw*fh/(img.shape[0]*img.shape[1])
        cx = (x+fw/2)/img.shape[1]
    
        if area < 0.025 and (cx < 0.25 or cx > 0.75):
            small_faces += 1
    
        if area >= 0.025:
            large_faces += 1
    
    cap.release()
    
    assert checked > 0, "Cannot read video"
    
    if Video_type == "Auto":
    
        if small_faces/checked >= 0.5:
            detected_type = "Gaming"
    
        elif multiple_faces/checked >= 0.4:
            detected_type = "Interview"
    
        elif large_faces/checked >= 0.4:
            detected_type = "Podcast"
    
        else:
            detected_type = "Vlog"
    
    else:
        detected_type = Video_type
    
    Gaming = detected_type == "Gaming"
    
    print("VIDEO TYPE:", detected_type)
    print("Gaming mode:", Gaming)
    print("AUTO DETECTION READY!")
    
    from sentence_transformers import SentenceTransformer
    
    highlight_model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device=DEVICE
    )
    
    print("AI HIGHLIGHT MODEL READY!")
    import numpy as np
    
    def ai_highlight_scores(texts):
        themes = {
            "Gaming": [
                "An exciting unexpected gaming moment",
                "A funny reaction or incredible victory",
                "A surprising mistake or intense challenge"
            ],
            "Podcast": [
                "A fascinating story with a surprising ending",
                "Valuable advice and powerful insights",
                "An interesting controversial opinion"
            ],
            "Interview": [
                "A surprising revelation or confession",
                "A powerful emotional answer",
                "An inspiring personal experience"
            ],
            "Vlog": [
                "A funny unexpected event",
                "An exciting memorable experience",
                "An emotional or surprising story"
            ]
        }
    
        prompts = themes.get(detected_type, themes["Vlog"])
    
        vectors = highlight_model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False
        )
    
        refs = highlight_model.encode(
            prompts,
            normalize_embeddings=True,
            show_progress_bar=False
        )
    
        similarity = (vectors @ refs.T).max(axis=1)
    
        return np.clip(
            (similarity + 1) * 50, 0, 100
        )
    
    print("AI SCORING SYSTEM READY!")
    import subprocess
    import numpy as np
    
    print("Analyzing audio energy...", flush=True)
    
    audio_result = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-i", str(source),
            "-vn", "-ac", "1",
            "-ar", "16000",
            "-f", "f32le", "-"
        ],
        capture_output=True,
        check=True
    )
    
    audio = np.frombuffer(
        audio_result.stdout,
        dtype=np.float32
    )
    
    assert len(audio) > 0, "No audio found"
    
    step = 8000
    
    energy = np.array([
        np.sqrt(np.mean(audio[i:i+step] ** 2))
        for i in range(0, len(audio), step)
    ])
    
    low = np.percentile(energy, 20)
    high = np.percentile(energy, 95)
    
    audio_energy = np.clip(
        (energy - low) / max(high-low, 0.000001),
        0, 1
    )
    
    def audio_score(start, end):
        a = max(0, int(start * 2))
        b = min(len(audio_energy), int(end * 2))
    
        part = audio_energy[a:b]
    
        if len(part) == 0:
            return 0.0
    
        excitement = np.percentile(part, 90)
        activity = np.mean(part > 0.15)
        hook = np.max(part[:6])
    
        return float(100 * (
            0.45 * excitement +
            0.30 * hook +
            0.25 * activity
        ))
    
    del audio, audio_result
    
    print("AUDIO ANALYSIS READY!")
    import numpy as np
    import re
    
    def smart_highlight_scores(texts, items):
    
        semantic = ai_highlight_scores(texts)
    
        hooks = [
            "A surprising statement that creates curiosity",
            "An unexpected revelation",
            "A powerful question that grabs attention",
            "An exciting or shocking reaction",
            "A fascinating personal confession"
        ]
    
        openings = [
            " ".join(t.split()[:12])
            for t in texts
        ]
    
        vectors = highlight_model.encode(
            openings,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False
        )
    
        refs = highlight_model.encode(
            hooks,
            normalize_embeddings=True,
            show_progress_bar=False
        )
    
        hook_scores = np.clip(
            (vectors @ refs.T).max(axis=1) * 100,
            0, 100
        )
    
        sound_scores = np.array([
            audio_score(c[1], c[2])
            for c in items
        ])
    
        scores = (
            0.40 * semantic +
            0.30 * hook_scores +
            0.30 * sound_scores
        )
    
        return np.clip(scores, 0, 100)
    
    
    import cv2
    import numpy as np
    
    print("Analyzing visual moments...", flush=True)
    
    cap = cv2.VideoCapture(str(source))
    assert cap.isOpened(), "Cannot open video"
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert fps > 0, "Invalid FPS"
    
    interval = max(1, round(fps / 2))
    
    motion = []
    previous = None
    i = 0
    
    while cap.grab():
        if i % interval == 0:
            ok, frame = cap.retrieve()
    
            if not ok:
                break
    
            gray = cv2.cvtColor(
                cv2.resize(frame, (160, 90)),
                cv2.COLOR_BGR2GRAY
            )
    
            if previous is None:
                motion.append(0.0)
            else:
                diff = cv2.absdiff(gray, previous)
                motion.append(float(np.mean(diff)))
    
            previous = gray
    
        i += 1
    
    cap.release()
    
    motion = np.array(motion)
    assert len(motion) > 0
    
    low = np.percentile(motion, 20)
    high = np.percentile(motion, 95)
    
    visual_energy = np.clip(
        (motion - low) / max(high-low, 0.000001),
        0, 1
    )
    
    visual_rate = fps / interval
    
    def visual_score(start, end):
        a = max(0, int(start * visual_rate))
        b = min(len(visual_energy), int(end * visual_rate))
    
        part = visual_energy[a:b]
    
        if len(part) == 0:
            return 0.0
    
        return float(100 * (
            0.6 * np.percentile(part, 90) +
            0.4 * np.mean(part)
        ))
    
    print("VISUAL ANALYSIS READY!")
    import numpy as np
    
    def ultimate_highlight_scores(texts, items):
    
        base = smart_highlight_scores(texts, items)
    
        visual = np.array([
            visual_score(c[1], c[2])
            for c in items
        ])
    
        weights = {
            "Gaming": 0.35,
            "Vlog": 0.25,
            "Podcast": 0.05,
            "Interview": 0.05
        }
    
        weight = weights.get(detected_type, 0.25)
    
        return np.clip(
            (1-weight) * base + weight * visual,
            0, 100
        )
    
    import os
    import cv2
    import json
    import numpy as np
    import subprocess
    import urllib.request
    import shutil
    import time
    
    
    duration = float(subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1", source
    ]))
    
    candidates = []
    candidate_texts = []
    
    for s in data:
        start = max(0, s["start"] - 0.5)
        end = min(duration, start + Clip_duration)
    
        text = " ".join(
            x["text"] for x in data
            if start <= x["start"] < end
        ).lower()
    
        score = len(text.split())
    
        for word in [
            "crazy", "bro", "wow", "what",
            "wait", "oh my god", "never"
        ]:
            score += 8 * text.count(word)
    
        if end-start >= min(15, duration):
            candidates.append((score,start,end))
            candidate_texts.append(text)
    
    if not candidates:
        candidates = [(0, 0, min(duration, Clip_duration))]
        candidate_texts = [""]
    scores = ultimate_highlight_scores(candidate_texts, candidates)
    candidates = [(float(s), c[1], c[2]) for s,c in zip(scores,candidates)]
    selected = []
    
    for item in sorted(candidates, reverse=True):
        if all(
            item[2] <= x[1] or item[1] >= x[2]
            for x in selected
        ):
            selected.append(item)
    
        if len(selected) >= Number_of_clips:
            break
    
    assert selected, "No clips found"
    print(f"Selected {len(selected)} of {Number_of_clips} requested clips")
    for rank, (score,start,end) in enumerate(selected,1):
        print(f"Clip {rank}: {score:.1f}/100 | {start:.1f}s - {end:.1f}s")
    
    folder = work + "/Final_Clips"
    os.makedirs(folder, exist_ok=True)
    
    def run(args):
        p = subprocess.run(args, capture_output=True, text=True)
        if p.returncode:
            print(p.stdout, p.stderr)
            raise RuntimeError("Command failed; see details above")
    
    def stamp(t):
        cs = round(max(0,t)*100)
        h,cs = divmod(cs,360000)
        m,cs = divmod(cs,6000)
        s,cs = divmod(cs,100)
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"
    
    for n, (_,start,end) in enumerate(selected,1):
    
        print(f"Creating clip {n}...",flush=True)
    
        raw = work + "/raw.mp4"
        layout = work + "/layout.mp4"
    
        run([
            "ffmpeg","-y","-v","error",
            "-ss",str(start),
            "-i",source,
            "-t",str(end-start),
            "-vf",f"fps={source_fps}",
            "-c:v",encoder,
            "-preset",preset,
            "-c:a","aac",raw
        ])
    
        cap = cv2.VideoCapture(raw)
        assert cap.isOpened(), "Cannot open clip"
    
        fps = cap.get(cv2.CAP_PROP_FPS)
    
        out = cv2.VideoWriter(
            layout,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,(720,1280)
        )
    
        assert out.isOpened(), "Video writer failed"
    
        face_h = 0
        center = None
        count = 0
        last_face = -100
    
        while True:
            ok,frame = cap.read()
    
            if not ok:
                break
    
            h,w = frame.shape[:2]
    
            if detected_type != "Vlog" and count % 5 == 0:
                r = min(640/w,640/h,1)
    
                small = cv2.resize(
                    frame,(int(w*r),int(h*r))
                )
    
                detector.setInputSize(
                    (small.shape[1],small.shape[0])
                )
    
                _,faces = detector.detect(small)
    
                if faces is not None:
                    face = max(
                        faces,key=lambda f:f[2]*f[3]
                    )
    
                    x,y,fw,fh = face[:4]/r
    
                    target = np.array([
                        x+fw/2,y+fh*0.8,fw
                    ])
    
                    center = target if center is None else (
                        center*0.8+target*0.2
                    )
    
                    last_face = count
    
            bg = cv2.resize(frame,(90,160))
            bg = cv2.GaussianBlur(bg,(31,31),0)
    
            canvas = cv2.resize(bg,(720,1280))
            canvas = (canvas*0.55).astype(np.uint8)
    
            ratio = min(720/w,1280/h)
    
            game_w = max(1,round(w*ratio))
            game_h = max(1,round(h*ratio))
    
            face_h = 1280-game_h
    
            if Gaming:
                panel_h = face_h
            else:
                panel_h = 1280
    
            if Gaming and panel_h > 0 and center is not None and count-last_face < 50:
    
                cx,cy,fw = center
                r = 720/panel_h
    
                cw = max(1,int(
                    min(w,h*r,max(fw*3,120))
                ))
    
                ch = max(1,min(h,int(cw/r)))
    
                x = int(np.clip(cx-cw/2,0,w-cw))
                y = int(np.clip(cy-ch/2,0,h-ch))
    
                crop = frame[y:y+ch,x:x+cw]
    
                canvas[:panel_h] = cv2.resize(
                    crop,(720,panel_h)
                )
    
            game = cv2.resize(frame,(game_w,game_h))
            gx = (720-game_w)//2
    
            if Gaming:
                canvas[face_h:,gx:gx+game_w] = game
            elif detected_type == "Vlog":
                bg = cv2.resize(frame, (720, 1280))
                small = cv2.resize(bg, (90, 160))
                small = cv2.GaussianBlur(small, (15, 15), 0)
                canvas = cv2.resize(small, (720, 1280))
                canvas = (canvas * 0.65).astype(np.uint8)
    
                scale = min(720 / w, 1280 / h)
                nw = max(1, int(w * scale))
                nh = max(1, int(h * scale))
    
                video = cv2.resize(frame, (nw, nh))
    
                x = (720 - nw) // 2
                y = (1280 - nh) // 2
    
                canvas[y:y+nh, x:x+nw] = video
    
            else:
                cw = min(w, int(h * 720 / 1280))
                ch = min(h, int(w * 1280 / 720))
                cx = w / 2
    
                if center is not None and count-last_face < 50:
                    cx = center[0]
    
                x = int(np.clip(cx-cw/2, 0, w-cw))
                y = (h-ch)//2
    
                crop = frame[y:y+ch, x:x+cw]
                canvas = cv2.resize(crop, (720,1280))
    
            out.write(canvas)
            count += 1
    
        cap.release()
        out.release()
    
        words = [
            w for s in data
            for w in s.get("words",[])
            if w[0] >= start
            and w[1] <= end
            and w[2].strip()
        ]
    
        ass = """[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Liberation Sans,34,&H00FFFFFF,&H0000FFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,5,30,30,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    
        pos = max(80,face_h-45) if Gaming else 900
    
        for k in range(0,len(words),3):
    
            group = words[k:k+3]
    
            for q,current in enumerate(group):
    
                a = current[0]-start
                b = current[1]-start
    
                if b <= a:
                    continue
    
                parts = []
    
                for p,w in enumerate(group):
    
                    word = w[2].strip().upper()
                    word = word.replace("{","")
                    word = word.replace("}","")
                    word = word.replace("\\","")
    
                    color = (
                        r"{\c&H00FFFF&}"
                        if p == q else
                        r"{\c&HFFFFFF&}"
                    )
    
                    parts.append(color+word)
    
                text = " ".join(parts)
    
                ass += (
                    f"Dialogue: 0,{stamp(a)},{stamp(b)},"
                    "Default,,0,0,0,,"
                    + f"{{\\pos(360,{pos})}}"
                    + text + "\n"
                )
    
        subtitle_path = work + "/captions.ass"
    
        with open(subtitle_path,"w",
                  encoding="utf-8") as f:
            f.write(ass)
    
        output = folder + f"/clip_{n}.mp4"
    
        args = [
            "ffmpeg","-y","-v","error",
            "-i",layout,
            "-i",raw,
            "-map","0:v:0",
            "-map","1:a:0?"
        ]
    
        if Subtitles:
            args += ["-vf",f"ass={subtitle_path}"]
    
        args += [
            "-c:v",encoder,
            "-preset",preset,
            *quality,
            "-pix_fmt","yuv420p",
            "-c:a","aac",
            "-movflags","+faststart",
            "-shortest",output
        ]
    
        run(args)
    
        print(f"CLIP {n} READY!",flush=True)
    
    zip_path = shutil.make_archive(work + "/AI_Clips", "zip", folder)
    print("ALL CLIPS READY!", flush=True)
    return folder, zip_path, selected, detected_type
