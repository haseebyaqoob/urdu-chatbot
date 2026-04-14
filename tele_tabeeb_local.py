import os
import sys
import time
import tempfile
import re
import json
from datetime import datetime
import math

import numpy as np
import pandas as pd
import sounddevice as sd
import soundfile as sf
from gtts import gTTS
import pygame
from Levenshtein import ratio as levenshtein_ratio
import whisper
import matplotlib.pyplot as plt

try:
    import noisereduce as nr
    HAVE_NOISEREDUCE = True
except Exception:
    HAVE_NOISEREDUCE = False

SAMPLE_RATE = 16000
RECORD_MAX_SECONDS = 12
CSV_FILE = "customer_feedback.csv"
SUMMARY_CSV = "summary_report.csv"
SUMMARY_PNG = "summary_plot.png"
DEFAULT_WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")
INPUT_DEVICE_ENV = os.environ.get("INPUT_DEVICE")

CALIB_BLOCK_DUR = 0.1
CALIB_BLOCKS = 30
CALIB_MULTIPLIER = 2.0
MIN_THRESHOLD = 12.0
SPEECH_BLOCK_DURATION = 0.1
WAIT_SPEECH_TIMEOUT = 10

YES_KEYWORDS = ["ہاں","جی ہاں","جی","haan","haa","han","jee","ji","yes","haanji","هاں","zaroor","bilkul"]
NO_KEYWORDS  = ["نہیں","nahin","nahi","no","na","naa","bilkul nahi","bilkul نہیں"]
MAYBE_KEYWORDS = ["شاید","shayad","maybe","ho sakta","mumkin","shayad ho sakta"]

RING_WORDS = {
    "1-3": ["ایک","1","١","ایک سے تین","1-3","1 to 3","1-3 rings","1 se 3","ek se teen","ek"],
    "4-6": ["چار","4","۴","4-6","4 to 6","4-6 rings","4 se 6","char","chaar"],
    "7-9": ["سات","7","۷","7-9","7 to 9","7-9 rings","7 se 9","saat","saat se nou","saat se naw","saat se 9"],
    "10+": ["دس","10","۱۰","زیادہ","زیادہ سے","more","more than 10","10+"]
}

QUESTIONS = [
    {"id":1, "text": "کیا کال فوری جواب دی گئی تھی یا آپ کو انتظار کرنا پڑا؟", "type":"rings"},
    {"id":2, "text": "کیا ٹیلی-طبیب ایجنٹ نے آپ کی ضرورت یا سوال کو سمجھا؟", "type":"ynm"},
    {"id":3, "text": "کیا ایجنٹ کی آواز/لہجہ نے آپ میں اعتماد پیدا کیا؟", "type":"ynm"},
    {"id":4, "text": "کیا ایجنٹ کے جوابات آپ کے لیے مفید تھے؟", "type":"ynm"},
    {"id":5, "text": "کیا ایجنٹ نے مسئلہ حل کرنے میں دلچسپی اور واضح مشورہ دیا؟", "type":"ynm"},
    {"id":6, "text": "کیا آپ ذاتی معلومات بتاتے ہوئے آرام محسوس کرتے ہیں؟", "type":"ynm"},
    {"id":7, "text": "کیا ایجنٹ آپ کے ساتھ مہذب طریقے سے پیش آیا؟", "type":"ynm"},
    {"id":8, "text": "کیا آپ 1123 ہیلپ لائن پر کسی بھی وقت کال کر سکتے ہیں؟", "type":"ynm"},
    {"id":9, "text": "کیا آپ دوبارہ یہ سروس استعمال کریں گے یا اسے کسی کو تجویز کریں گے؟", "type":"ynm"},
]

CSV_COLUMNS = ["Timestamp","QuestionIndex","Question","RawTranscription","Normalized"]
DEVICE_CONFIG = os.path.join(os.path.expanduser("~"), ".tele_tabeeb_device.json")

def ensure_csv_exists(path=CSV_FILE):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        pd.DataFrame(columns=CSV_COLUMNS).to_csv(path, index=False, encoding='utf-8-sig')
        return
    try:
        df = pd.read_csv(path, nrows=3, encoding='utf-8-sig')
        missing = [c for c in CSV_COLUMNS if c not in df.columns]
        if missing:
            try:
                os.replace(path, path + ".bak")
            except Exception:
                pass
            pd.DataFrame(columns=CSV_COLUMNS).to_csv(path, index=False, encoding='utf-8-sig')
    except Exception:
        pd.DataFrame(columns=CSV_COLUMNS).to_csv(path, index=False, encoding='utf-8-sig')

def play_tts(text, lang="ur"):
    fname = None
    try:
        tts = gTTS(text=text, lang=lang)
        tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        tmp.close()
        fname = tmp.name
        tts.save(fname)
        pygame.mixer.init()
        pygame.mixer.music.load(fname)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.05)
        pygame.mixer.music.unload()
        pygame.mixer.quit()
    except Exception as e:
        print("TTS/playback error (continuing):", e)
    finally:
        if fname and os.path.exists(fname):
            try: os.remove(fname)
            except: pass

def play_wav_debug(path):
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.05)
        pygame.mixer.quit()
    except Exception as e:
        try:
            data, sr = sf.read(path, dtype='int16')
            sd.play(data, sr)
            sd.wait()
        except Exception:
            print("Playback failed:", e)

def rms_from_block(block):
    if len(block) == 0: return 0.0
    a = block.astype(np.float32)
    return math.sqrt(float(np.mean(a*a)))

def calibrate_threshold(device_idx, fs=SAMPLE_RATE, block_dur=CALIB_BLOCK_DUR, blocks=CALIB_BLOCKS, multiplier=CALIB_MULTIPLIER):
    block_samples = int(block_dur * fs)
    rms_vals = []
    print("Calibrating ambient noise — please be quiet for ~2-3 seconds...")
    try:
        with sd.InputStream(device=device_idx, samplerate=fs, channels=1, dtype='int16') as stream:
            for _ in range(blocks):
                frames, _ = stream.read(block_samples)
                frames = frames.reshape(-1)
                rms_vals.append(rms_from_block(frames))
    except Exception as e:
        print("Calibration error:", e)
        return max(MIN_THRESHOLD, 300.0)
    ambient = float(np.mean(rms_vals)) if rms_vals else 0.0
    thr = max(MIN_THRESHOLD, ambient * multiplier)
    print(f"Ambient RMS={ambient:.1f} -> threshold set to {thr:.1f}")
    return thr

def wait_for_speech_start(device_idx, timeout, fs, block_dur, threshold):
    block_samples = int(block_dur * fs)
    max_blocks = int(timeout / block_dur)
    try:
        with sd.InputStream(device=device_idx, samplerate=fs, channels=1, dtype='int16') as stream:
            for _ in range(max_blocks):
                frames, _ = stream.read(block_samples)
                frames = frames.reshape(-1)
                level = rms_from_block(frames)
                if level >= threshold:
                    return True
            return False
    except Exception as e:
        print("Mic error during wait_for_speech_start:", e)
        return False

def record_until_silence(device_idx, fs=SAMPLE_RATE, max_seconds=RECORD_MAX_SECONDS,
                         block_dur=0.25, silence_secs=0.9, threshold=None):
    if threshold is None:
        threshold = max(MIN_THRESHOLD, 10.0)
    block_samples = int(block_dur * fs)
    max_blocks = int(max_seconds / block_dur)
    silence_blocks_needed = max(1, int(silence_secs / block_dur))
    recorded = []
    print(f"Recording (until silence) up to {max_seconds}s...")
    try:
        with sd.InputStream(device=device_idx, samplerate=fs, channels=1, dtype='int16') as stream:
            speech_started = False
            silent_blocks = 0
            for i in range(max_blocks):
                frames, _ = stream.read(block_samples)
                frames = frames.reshape(-1)
                recorded.append(frames.copy())
                level = rms_from_block(frames)
                if not speech_started:
                    if level >= threshold:
                        speech_started = True
                        silent_blocks = 0
                else:
                    if level < threshold:
                        silent_blocks += 1
                        if silent_blocks >= silence_blocks_needed:
                            break
                    else:
                        silent_blocks = 0
    except Exception as e:
        print("Recording error:", e)
        return None

    if not recorded:
        return None
    arr = np.concatenate(recorded, axis=0)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    try:
        sf.write(tmp.name, arr, fs, subtype='PCM_16')
    except Exception as e:
        print("Could not write WAV:", e)
        return None
    try:
        sz = os.path.getsize(tmp.name)
    except Exception:
        sz = -1
    print("Recorded wav:", tmp.name, "size:", sz)
    return tmp.name

def load_whisper_model(name=DEFAULT_WHISPER_MODEL):
    print(f"Loading Whisper model '{name}' (this can take some time)...")
    model = whisper.load_model(name)
    return model

def denoise_and_normalize_wav(path):
    try:
        y, sr = sf.read(path, dtype='float32')
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        maxv = max(1e-9, np.max(np.abs(y)))
        y = y / maxv
        if HAVE_NOISEREDUCE and len(y) > int(0.5*sr):
            try:
                noise_clip = y[: int(0.5 * sr)]
                y = nr.reduce_noise(y=y, sr=sr, y_noise=noise_clip, prop_decrease=1.0)
            except Exception as e:
                print("noisereduce failed (continuing):", e)
        y16 = (y * 32767.0).astype(np.int16)
        sf.write(path, y16, sr, subtype='PCM_16')
    except Exception as e:
        print("Denoise/normalize skipped (continuing):", e)

def transcribe_whisper(path, model):
    try:
        try:
            denoise_and_normalize_wav(path)
        except Exception:
            pass

        initial = (
            "ہاں، نہیں، شاید، ایک، دو، تین، چار، پانچ، چھ، سات، آٹھ، نو، دس, "
            "1,2,3,4,5,6,7,8,9,10, "
            "ek, do, teen, chaar, saat, nau, ek se teen, char se chay, saat se nou, 10+"
        )

        try:
            result = model.transcribe(path, language="ur", fp16=False, initial_prompt=initial)
            return result.get("text","").strip()
        except TypeError:
            result = model.transcribe(path, language="ur", fp16=False)
            return result.get("text","").strip()
    except Exception as e:
        print("Whisper transcription error:", e)
        return ""

def text_to_tokens(s):
    return re.findall(r"[\w\u0600-\u06FF]+", (s or "").lower())

def normalize_ynm(text):
    t = (text or "").lower()
    for w in YES_KEYWORDS:
        if re.search(r"\b" + re.escape(w) + r"\b", t): return "Yes"
    for w in NO_KEYWORDS:
        if re.search(r"\b" + re.escape(w) + r"\b", t): return "No"
    for w in MAYBE_KEYWORDS:
        if re.search(r"\b" + re.escape(w) + r"\b", t): return "Maybe"
    tokens = text_to_tokens(t)
    best = ("Maybe", 0.0)
    for tok in tokens:
        for label, kwlist in [("Yes", YES_KEYWORDS), ("No", NO_KEYWORDS), ("Maybe", MAYBE_KEYWORDS)]:
            for kw in kwlist:
                score = levenshtein_ratio(tok, kw)
                if score > best[1]:
                    best = (label, score)
    return best[0] if best[1] >= 0.65 else "Maybe"

NUM_WORDS_URDU = {
    "صفر":0,"ایک":1,"دو":2,"تین":3,"چار":4,"پانچ":5,"چھ":6,"سات":7,"آٹھ":8,"نو":9,"دس":10
}
ROMAN_TO_NUM = {
    "one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,"ten":10,
    "1":1,"2":2,"3":3,"4":4,"5":5,"6":6,"7":7,"8":8,"9":9,"10":10,
    "saat":7,"nau":9,"nou":9,"naw":9,"nau":9
}

BUCKET_PHRASES = {
    "1-3": ["1","one","ایک","ek","ایک سے تین","1-3","1 to 3","ek se teen"],
    "4-6": ["4","four","چار","char","چار سے چھ","4-6","4 to 6","char se chay"],
    "7-9": ["7","seven","سات","saat","سات سے نو","7-9","7 to 9","saat se nou","saat se naw","saat se 9"],
    "More than 10 rings": ["10","ten","دس","زیادہ","زیادہ سے","more than 10","10+"]
}

def normalize_rings(text):
    t = (text or "").lower()
    if not t or t.strip() == "":
        return "No answer"

    if any(x in t for x in ["no answer","no response","نہیں","کال موصول نہیں","نہ ملا","نہیں ملا"]):
        return "No answer"

    nums = re.findall(r"[\d\u06F0-\u06F9]+", t)
    if nums:
        try:
            s = nums[0]
            s2 = s.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹","0123456789"))
            n = int(s2)
            if 1 <= n <= 3: return "1-3 rings"
            if 4 <= n <= 6: return "4-6 rings"
            if 7 <= n <= 9: return "7-9 rings"
            if n >= 10: return "More than 10 rings"
        except:
            pass

    range_match = re.search(r"([\w\u0600-\u06FF]+)\s*(سے|to|-)\s*([\w\u0600-\u06FF]+)", t)
    if range_match:
        a, _, b = range_match.group(1), range_match.group(2), range_match.group(3)
        def tok_to_num(tok):
            tok = tok.strip().lower()
            if tok in NUM_WORDS_URDU: return NUM_WORDS_URDU[tok]
            if tok in ROMAN_TO_NUM: return ROMAN_TO_NUM[tok]
            for k,v in NUM_WORDS_URDU.items():
                if levenshtein_ratio(tok, k) > 0.75: return v
            for k,v in ROMAN_TO_NUM.items():
                if levenshtein_ratio(tok, k) > 0.85: return v
            return None
        na = tok_to_num(a)
        nb = tok_to_num(b)
        if na is not None and nb is not None:
            low = min(na, nb); high = max(na, nb)
            if high <= 3: return "1-3 rings"
            if high <= 6 and low >= 4: return "4-6 rings"
            if high <= 9 and low >= 7: return "7-9 rings"
            if high >= 10: return "More than 10 rings"
            if low <=3 and high <=6: return "4-6 rings"
            if low <=6 and high <=9: return "7-9 rings"

    for bucket, words in RING_WORDS.items():
        for w in words:
            if w in t:
                if bucket == "1-3": return "1-3 rings"
                if bucket == "4-6": return "4-6 rings"
                if bucket == "7-9": return "7-9 rings"
                if bucket == "10+": return "More than 10 rings"

    best = ("Unknown", 0.0)
    for bucket, phrases in BUCKET_PHRASES.items():
        for p in phrases:
            score = levenshtein_ratio(t, p)
            if score > best[1]:
                best = (bucket, score)
            tokens = text_to_tokens(t)
            for tok in tokens:
                s2 = levenshtein_ratio(tok, p)
                if s2 > best[1]:
                    best = (bucket, s2)
    if best[1] >= 0.55:
        if best[0] == "More than 10 rings":
            return "More than 10 rings"
        if best[0] == "1-3": return "1-3 rings"
        if best[0] == "4-6": return "4-6 rings"
        if best[0] == "7-9": return "7-9 rings"
        if best[0] in ["1-3","4-6","7-9"]:
            return {
                "1-3":"1-3 rings","4-6":"4-6 rings","7-9":"7-9 rings"
            }[best[0]]

    tokens = text_to_tokens(t)
    for tok in tokens:
        if tok in NUM_WORDS_URDU:
            n = NUM_WORDS_URDU[tok]
            if n <=3: return "1-3 rings"
            if n <=6: return "4-6 rings"
            if n <=9: return "7-9 rings"
            return "More than 10 rings"
        if tok in ROMAN_TO_NUM:
            n = ROMAN_TO_NUM[tok]
            if n <=3: return "1-3 rings"
            if n <=6: return "4-6 rings"
            if n <=9: return "7-9 rings"
            return "More than 10 rings"

    return "Unknown"

def save_summary(csv_path=CSV_FILE, out_csv=SUMMARY_CSV, out_png=SUMMARY_PNG):
    try:
        df = pd.read_csv(csv_path, encoding='utf-8-sig')
    except Exception as e:
        print("Could not read CSV for summary:", e)
        return
    if any(c not in df.columns for c in ["QuestionIndex","Normalized"]):
        print("CSV missing required columns; skipping summary.")
        return
    if df.empty:
        print("No records to summarize.")
        return
    try:
        summary = df.groupby(["QuestionIndex","Normalized"]).size().reset_index(name="Count")
        pivot = summary.pivot(index="QuestionIndex", columns="Normalized", values="Count").fillna(0).astype(int)
        pivot.to_csv(out_csv, encoding='utf-8-sig')
        print(f"Saved summary to {out_csv}")
        if len(pivot) > 0:
            first_q = pivot.iloc[0]
            ax = first_q.plot(kind="bar", rot=0, title=f"Question {pivot.index[0]} responses")
            ax.set_ylabel("Count")
            fig = ax.get_figure()
            fig.tight_layout()
            fig.savefig(out_png)
            plt.close(fig)
            print(f"Saved chart to {out_png}")
    except Exception as e:
        print("Could not create summary/chart:", e)

def save_device_config(idx):
    try:
        with open(DEVICE_CONFIG, "w", encoding="utf-8") as fh:
            json.dump({"input_device_index": int(idx)}, fh)
    except Exception as e:
        print("Could not save device config:", e)

def pick_input_device():
    try:
        devs = sd.query_devices()
    except Exception as e:
        print("Could not query devices:", e)
        return None
    if INPUT_DEVICE_ENV:
        try:
            idx = int(INPUT_DEVICE_ENV)
            if 0 <= idx < len(devs) and devs[idx].get("max_input_channels",0) > 0:
                print(f"Using forced input device index [{idx}] from INPUT_DEVICE env var")
                save_device_config(idx)
                return idx
            else:
                print("INPUT_DEVICE env var invalid or device has no input channels.")
        except Exception:
            print("INPUT_DEVICE env var not a valid integer; ignoring.")
    try:
        if os.path.exists(DEVICE_CONFIG):
            with open(DEVICE_CONFIG, "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            saved = int(cfg.get("input_device_index", -1))
            if 0 <= saved < len(devs) and devs[saved].get("max_input_channels",0) > 0:
                print(f"Re-using previously saved device [{saved}]: {devs[saved]['name']}")
                return saved
            else:
                print("Previously saved device no longer valid; will auto-select.")
    except Exception as e:
        print("Could not read device config:", e)
    preferred_keys = ["internal microphone", "microphone array", "conexant", "realtek", "internal mic", "mic", "capture", "input"]
    avoid_keys = ["microsoft sound mapper", "stereo mix", "virtual", "output", "loopback"]
    candidates = []
    for i, d in enumerate(devs):
        if d.get("max_input_channels", 0) <= 0:
            continue
        name = str(d.get("name","")).lower()
        if any(a in name for a in avoid_keys):
            continue
        score = sum(1 for k in preferred_keys if k in name)
        candidates.append((score, i, d.get("name","")))
    if candidates:
        candidates.sort(key=lambda x: (-x[0], x[1]))
        chosen = candidates[0][1]
        print(f"Auto-selected input device [{chosen}]: {devs[chosen]['name']}")
        save_device_config(chosen)
        return chosen
    for i, d in enumerate(devs):
        if d.get("max_input_channels", 0) > 0:
            print("Fallback picked input device:", i, d.get("name"))
            save_device_config(i)
            return i
    print("No input device found.")
    return None

def main():
    print("=== Tele-Tabeeb (rings-improved) ===")
    ensure_csv_exists(CSV_FILE)
    in_dev = pick_input_device()
    if in_dev is None:
        print("No usable microphone device found. Please attach/enable microphone and retry.")
        return
    try:
        print(f"Using input device [{in_dev}]: {sd.query_devices(in_dev)['name']}")
    except Exception:
        print("Using input device index:", in_dev)
    threshold = calibrate_threshold(device_idx=in_dev)
    model = load_whisper_model(DEFAULT_WHISPER_MODEL)
    for q in QUESTIONS:
        if q["type"] == "rings":
            opts = "اختیارات: ایک سے تین بار، چار سے چھ بار، سات سے نو بار، دس سے زیادہ یا کال موصول نہیں۔"
            speak_text = f"{q['text']}۔ {opts}"
        else:
            speak_text = q["text"]
        print("\nHost:", q["text"])
        play_tts(speak_text, lang="ur")
        try:
            pygame.mixer.init(frequency=SAMPLE_RATE)
            t = np.linspace(0, 0.18, int(SAMPLE_RATE*0.18), endpoint=False)
            beep = 0.5*np.sin(2*np.pi*900*t)
            stereo = np.column_stack((beep, beep))
            snd = pygame.sndarray.make_sound((stereo * 32767).astype(np.int16))
            snd.play()
            time.sleep(0.2)
            pygame.mixer.quit()
        except Exception:
            pass
        print(f"Waiting up to {WAIT_SPEECH_TIMEOUT}s for user to start speaking...")
        if not wait_for_speech_start(device_idx=in_dev, timeout=WAIT_SPEECH_TIMEOUT, fs=SAMPLE_RATE, block_dur=SPEECH_BLOCK_DURATION, threshold=threshold):
            print("No response detected.")
            raw_text = ""
        else:
            wav = record_until_silence(device_idx=in_dev, fs=SAMPLE_RATE, max_seconds=RECORD_MAX_SECONDS,
                                       block_dur=0.25, silence_secs=0.9, threshold=threshold)
            if wav:
                print("Playing back recorded audio (debug)...")
                try:
                    play_wav_debug(wav)
                except Exception:
                    pass
                raw_text = transcribe_whisper(wav, model)
                try: os.remove(wav)
                except: pass
            else:
                raw_text = ""
        if raw_text == "":
            print("Empty transcription. One quick retry...")
            if wait_for_speech_start(device_idx=in_dev, timeout=5, fs=SAMPLE_RATE, block_dur=SPEECH_BLOCK_DURATION, threshold=threshold):
                wav = record_until_silence(device_idx=in_dev, fs=SAMPLE_RATE, max_seconds=RECORD_MAX_SECONDS,
                                           block_dur=0.25, silence_secs=0.9, threshold=threshold)
                if wav:
                    try: play_wav_debug(wav)
                    except: pass
                    raw_text = transcribe_whisper(wav, model)
                    try: os.remove(wav)
                    except: pass
        print("Transcribed:", raw_text if raw_text else "(empty)")
        if q["type"] == "ynm":
            normalized = normalize_ynm(raw_text)
        elif q["type"] == "rings":
            normalized = "No answer" if raw_text == "" else normalize_rings(raw_text)
        else:
            normalized = "Unknown"
        timestamp = datetime.utcnow().isoformat()
        row = {"Timestamp":timestamp, "QuestionIndex":q["id"], "Question":q["text"],
               "RawTranscription": raw_text, "Normalized": normalized}
        try:
            pd.DataFrame([row], columns=CSV_COLUMNS).to_csv(CSV_FILE, mode='a', header=False, index=False, encoding='utf-8-sig')
        except Exception as e:
            print("CSV write error:", e)
        print(f"Saved: {row}")
    play_tts("آپ کے قیمتی وقت کا بہت شکریہ۔ خدا حافظ۔", lang="ur")
    print("Survey complete. Responses saved to:", CSV_FILE)
    save_summary()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by user. Exiting.")