import math
import subprocess
import wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SR = 48000
DUR = 30.0
N = int(SR * DUR)

def soft_clip(x, drive=1.2):
    return np.tanh(x * drive) / math.tanh(drive)

def lowpass_1pole(sig, cutoff_hz):
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / SR
    alpha = dt / (rc + dt)
    out = np.zeros_like(sig)
    y = 0.0
    for i in range(len(sig)):
        y += alpha * (sig[i] - y)
        out[i] = y
    return out

def generate_soundtrack():
    t = np.linspace(0.0, DUR, N, endpoint=False, dtype=np.float64)
    left = np.zeros(N, dtype=np.float64)
    right = np.zeros(N, dtype=np.float64)

    # 1. Warm Cinematic Lo-Fi Ambient Pad (Am9 -> Fmaj7 -> Cmaj9 -> Em7)
    # 4 bars over 15s (3.75s per chord), loops twice = 30s
    chords = [
        [220.00, 261.63, 329.63, 392.00, 493.88], # Am9
        [174.61, 220.00, 261.63, 329.63, 392.00], # Fmaj9
        [130.81, 196.00, 246.94, 293.66, 329.63], # Cmaj9
        [164.81, 196.00, 246.94, 293.66, 392.00], # Em7
    ]
    bass_notes = [110.0, 87.31, 65.41, 82.41]
    chord_dur = 3.75

    pad_l = np.zeros(N, dtype=np.float64)
    pad_r = np.zeros(N, dtype=np.float64)

    for c_idx in range(8):
        start_s = c_idx * chord_dur
        end_s = min(DUR, (c_idx + 1) * chord_dur)
        i0 = int(start_s * SR)
        i1 = int(end_s * SR)
        seg_t = t[i0:i1] - start_s
        seg_len = i1 - i0

        # Smooth chord envelope
        atk = int(0.45 * SR)
        rel = int(0.55 * SR)
        env = np.ones(seg_len)
        env[:min(atk, seg_len)] = np.linspace(0, 1, min(atk, seg_len)) ** 1.5
        if seg_len > rel:
            env[-rel:] = np.linspace(1, 0, rel) ** 1.5

        notes = chords[c_idx % 4]
        bass = bass_notes[c_idx % 4]

        # Warm sub bass
        sub = 0.16 * np.sin(2 * np.pi * bass * seg_t) + 0.05 * np.sin(2 * np.pi * bass * 2 * seg_t)
        pad_l[i0:i1] += sub * env
        pad_r[i0:i1] += sub * env

        # Detuned stereo Rhodes/pad voices
        for ni, freq in enumerate(notes):
            detune = 0.0022 * (1 if ni % 2 == 0 else -1)
            vib = 1.0 + 0.0018 * np.sin(2 * np.pi * (0.35 + ni * 0.07) * seg_t)
            v_l = np.sin(2 * np.pi * freq * (1 + detune) * vib * seg_t)
            v_r = np.sin(2 * np.pi * freq * (1 - detune) * vib * seg_t)
            # Soft 2nd harmonic warmth
            v_l += 0.22 * np.sin(2 * np.pi * freq * 2.0 * seg_t)
            v_r += 0.22 * np.sin(2 * np.pi * freq * 2.0 * seg_t)
            amp = 0.055 / (1.0 + ni * 0.12)
            pad_l[i0:i1] += v_l * env * amp
            pad_r[i0:i1] += v_r * env * amp

    # Gentle LFO breathing + dynamic lift after hook & at climax (Step 10 / Outro)
    lfo = 0.88 + 0.12 * np.sin(2 * np.pi * 0.25 * t)
    dyn = np.where(t < 1.0, 0.55, np.where(t < 22.4, 0.85, 1.08))
    left += pad_l * lfo * dyn
    right += pad_r * lfo * dyn

    # 2. Soft Lo-Fi Pulse / Heartbeat Kick (subtle, 96 BPM = 0.625s/beat, from t=3.5s to 29.0s)
    beat_dur = 0.625
    cur = 3.5
    beat_idx = 0
    while cur < 29.0:
        i0 = int(cur * SR)
        k_len = int(0.22 * SR)
        if i0 + k_len < N:
            kt = np.linspace(0, 0.22, k_len, endpoint=False)
            if beat_idx % 2 == 0:
                # Soft muffled kick
                f_sweep = 48.0 + 95.0 * np.exp(-kt * 28.0)
                phase = 2 * np.pi * np.cumsum(f_sweep) / SR
                kick = 0.16 * np.sin(phase) * np.exp(-kt * 14.0)
                left[i0:i0+k_len] += kick
                right[i0:i0+k_len] += kick
            else:
                # Very soft rim/tick
                rng = np.random.default_rng(100 + beat_idx)
                tick = 0.03 * rng.standard_normal(k_len) * np.exp(-kt * 55.0)
                left[i0:i0+k_len] += tick * 0.8
                right[i0:i0+k_len] += tick * 1.1
        cur += beat_dur
        beat_idx += 1

    # 3. Hook Wipe Whoosh (t=0.85s to 2.55s)
    w0, w1 = int(0.85 * SR), int(2.65 * SR)
    w_len = w1 - w0
    wt = np.linspace(0, 1.8, w_len, endpoint=False)
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(w_len)
    # Smooth band-limited whoosh via moving average + sine sweep
    kernel = np.ones(45) / 45.0
    whoosh_n = np.convolve(noise, kernel, mode="same")
    w_env = np.sin(np.pi * (wt / 1.8)) ** 1.6
    pan_l = np.linspace(0.9, 0.25, w_len)
    pan_r = np.linspace(0.25, 0.9, w_len)
    whoosh_tone = 0.08 * np.sin(2 * np.pi * (140 + 260 * (wt / 1.8)) * wt)
    left[w0:w1] += (whoosh_n * 0.42 + whoosh_tone) * w_env * pan_l
    right[w0:w1] += (whoosh_n * 0.42 + whoosh_tone) * w_env * pan_r

    # 4. Red Strikethrough Marker Swish (t=1.08s)
    s0 = int(1.08 * SR)
    s_len = int(0.32 * SR)
    st = np.linspace(0, 0.32, s_len, endpoint=False)
    swish = rng.standard_normal(s_len)
    swish = np.convolve(swish, np.ones(14) / 14.0, mode="same")
    s_env = np.sin(np.pi * (st / 0.32)) ** 1.2 * 0.28
    left[s0:s0+s_len] += swish * s_env
    right[s0:s0+s_len] += swish * s_env

    # 5. 10-Step Glass UI Chime Pops (t = 3.5 + i * 2.15)
    pentatonic = [523.25, 587.33, 659.25, 783.99, 880.00, 1046.50, 1174.66, 1318.51, 1567.98, 1760.00]
    for idx in range(10):
        t_step = 3.5 + idx * 2.15
        i0 = int(t_step * SR)
        c_len = int(0.45 * SR)
        if i0 + c_len < N:
            ct = np.linspace(0, 0.45, c_len, endpoint=False)
            f = pentatonic[idx]
            chime = (
                0.11 * np.sin(2 * np.pi * f * ct) * np.exp(-ct * 11.0)
                + 0.045 * np.sin(2 * np.pi * f * 2.0 * ct) * np.exp(-ct * 18.0)
                + 0.06 * np.sin(2 * np.pi * (f * 0.5) * ct) * np.exp(-ct * 24.0)
            )
            # Slight stereo alternate
            pl = 0.65 if idx % 2 == 0 else 0.45
            pr = 1.1 - pl
            left[i0:i0+c_len] += chime * pl
            right[i0:i0+c_len] += chime * pr

    # 6. Cozy Rain Ambience fading in from Step 06 (t=14.0s to 30.0s)
    r0 = int(14.0 * SR)
    r_len = N - r0
    rain_raw = rng.standard_normal(r_len)
    rain_l = np.convolve(rain_raw, np.ones(18) / 18.0, mode="same")
    rain_raw2 = rng.standard_normal(r_len)
    rain_r = np.convolve(rain_raw2, np.ones(18) / 18.0, mode="same")
    r_env = np.minimum(1.0, np.linspace(0, 16.0, r_len) / 1.5) * 0.11
    left[r0:] += rain_l * r_env
    right[r0:] += rain_r * r_env

    # 7. Step 07 Practical Lights Warm Power-On Swell (t=16.1s)
    p0 = int(16.1 * SR)
    p_len = int(0.65 * SR)
    pt = np.linspace(0, 0.65, p_len, endpoint=False)
    p_env = np.sin(np.pi * (pt / 0.65)) * np.exp(-pt * 2.5)
    hum = 0.09 * (np.sin(2 * np.pi * 220 * pt) + 0.5 * np.sin(2 * np.pi * 330 * pt) + 0.35 * np.sin(2 * np.pi * 440 * pt))
    left[p0:p0+p_len] += hum * p_env
    right[p0:p0+p_len] += hum * p_env

    # 8. Step 10 Bloom + Outro Hero Shimmer Swell (t=22.4s & 25.0s)
    for t_mark, amp in [(22.4, 0.12), (25.0, 0.14)]:
        b0 = int(t_mark * SR)
        b_len = int(1.6 * SR)
        if b0 + b_len < N:
            bt = np.linspace(0, 1.6, b_len, endpoint=False)
            b_env = (1 - np.exp(-bt * 6.0)) * np.exp(-bt * 1.9)
            shimmer = (
                np.sin(2 * np.pi * 523.25 * bt)
                + 0.7 * np.sin(2 * np.pi * 659.25 * bt)
                + 0.6 * np.sin(2 * np.pi * 783.99 * bt)
                + 0.4 * np.sin(2 * np.pi * 1046.5 * bt)
            ) * amp * b_env * 0.35
            left[b0:b0+b_len] += shimmer
            right[b0:b0+b_len] += shimmer

    # Master fade in/out & soft limiter
    fade_in = int(0.15 * SR)
    fade_out = int(1.2 * SR)
    left[:fade_in] *= np.linspace(0, 1, fade_in)
    right[:fade_in] *= np.linspace(0, 1, fade_in)
    left[-fade_out:] *= np.linspace(1, 0, fade_out) ** 1.4
    right[-fade_out:] *= np.linspace(1, 0, fade_out) ** 1.4

    left = soft_clip(left * 1.35)
    right = soft_clip(right * 1.35)

    # Normalize safely to -1.5 dBFS
    peak = max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6)
    gain = 0.84 / peak
    stereo = np.stack([left * gain, right * gain], axis=1)
    pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)

    wav_path = ROOT / "soundtrack_30s.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"Generated audio: {wav_path} ({wav_path.stat().st_size / 1024:.1f} KB)")
    return wav_path

def mux_audio(video_in: Path, wav_in: Path, video_out: Path):
    tmp_out = video_out.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_in),
        "-i", str(wav_in),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(tmp_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-1200:])
    tmp_out.replace(video_out)
    print(f"Muxed audio into {video_out} ({video_out.stat().st_size / (1024*1024):.2f} MB)")

if __name__ == "__main__":
    wav = generate_soundtrack()
    master = ROOT / "NOVA_AI_Studio_3D_30s.mp4"
    web = ROOT / "NOVA_AI_Studio_3D_30s_web.mp4"
    mux_audio(master, wav, master)
    if web.exists():
        mux_audio(web, wav, web)
