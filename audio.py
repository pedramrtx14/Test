import wave
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
DUR = 32.0
N = int(SR * DUR)
t = np.linspace(0.0, DUR, N, endpoint=False)


def smoothstep(e0, e1, x):
    u = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def bandpass(sig, low, high, order=2):
    sos = butter(order, [low, high], btype="band", fs=SR, output="sos")
    return sosfilt(sos, sig)


def lowpass(sig, cutoff, order=2):
    sos = butter(order, cutoff, btype="low", fs=SR, output="sos")
    return sosfilt(sos, sig)


def stereo_reverb(stereo, wet=0.38):
    delays_ms = [31, 47, 73, 109, 157, 223, 317, 443]
    gains = [0.42, 0.36, 0.30, 0.25, 0.20, 0.16, 0.12, 0.08]
    rev_l = np.zeros(len(stereo))
    rev_r = np.zeros(len(stereo))
    for i, (ms, g) in enumerate(zip(delays_ms, gains)):
        d = int(ms * SR / 1000)
        src_l = stereo[:-d, 0] if i % 2 == 0 else stereo[:-d, 1]
        src_r = stereo[:-d, 1] if i % 2 == 0 else stereo[:-d, 0]
        rev_l[d:] += g * src_l
        rev_r[d:] += g * src_r
    rev_l = lowpass(rev_l, 4200.0, 2)
    rev_r = lowpass(rev_r, 4200.0, 2)
    return np.stack([stereo[:, 0] + wet * rev_l, stereo[:, 1] + wet * rev_r], axis=1)


def main():
    rng = np.random.default_rng(42)

    # 1. Deep Nebula Sub-Bass & Shimmering Cosmic Pad (0.0s - 32.0s)
    nebula_env = (
        smoothstep(0.0, 2.0, t)
        * (1.0 - 0.35 * smoothstep(24.0, 29.0, t))
        * (1.0 - smoothstep(30.8, 32.0, t))
    )
    sub = 0.28 * np.sin(2.0 * np.pi * 65.406 * t) + 0.14 * np.sin(2.0 * np.pi * 97.999 * t + 0.4)

    pad_freqs = [130.81, 196.00, 246.94, 293.66, 329.63]
    pad_l = np.zeros(N)
    pad_r = np.zeros(N)
    for idx, f in enumerate(pad_freqs):
        det = 0.0025 * (idx + 1)
        breath = 0.65 + 0.35 * np.sin(2.0 * np.pi * (0.11 + 0.03 * idx) * t + idx)
        s1 = np.sin(2.0 * np.pi * f * (1.0 - det) * t) + 0.25 * np.sin(4.0 * np.pi * f * (1.0 - det) * t)
        s2 = np.sin(2.0 * np.pi * f * (1.0 + det) * t) + 0.25 * np.sin(4.0 * np.pi * f * (1.0 + det) * t)
        pan = 0.5 + 0.35 * np.sin(idx * 1.7)
        pad_l += (1.0 - pan) * breath * s1 * 0.09
        pad_r += pan * breath * s2 * 0.09

    # 2. Moonlit Ocean Tide Wash (3.5s - 15.5s)
    noise = rng.normal(0.0, 1.0, N)
    ocean_l = lowpass(noise, 480.0, 2) * (0.6 + 0.4 * np.sin(2.0 * np.pi * 0.22 * t))
    ocean_r = lowpass(np.roll(noise, 1800), 520.0, 2) * (0.6 + 0.4 * np.cos(2.0 * np.pi * 0.22 * t))
    ocean_env = smoothstep(3.5, 7.2, t) * (1.0 - smoothstep(11.5, 16.0, t)) * 0.18

    # 3. Luminous Lotus Water Chimes (7.5s - 12.8s)
    chime_events = [
        (7.6, 523.25, -0.35), (8.1, 659.25, 0.30), (8.6, 783.99, -0.20),
        (9.1, 987.77, 0.40), (9.6, 1174.66, -0.30), (10.1, 1318.51, 0.25),
        (10.7, 1567.98, 0.00), (11.3, 1975.53, -0.15),
    ]
    chime_l = np.zeros(N)
    chime_r = np.zeros(N)
    for t0, f0, pan in chime_events:
        i0 = int(t0 * SR)
        nc = int(2.8 * SR)
        tc = np.arange(nc) / SR
        env_c = np.exp(-tc * 2.1) * (1.0 - np.exp(-tc * 180.0))
        bell = (
            0.70 * np.sin(2.0 * np.pi * f0 * tc)
            + 0.22 * np.sin(2.0 * np.pi * f0 * 2.0 * tc) * np.exp(-tc * 2.0)
            + 0.10 * np.sin(2.0 * np.pi * f0 * 3.01 * tc) * np.exp(-tc * 3.5)
        ) * env_c * 0.16
        i1 = min(N, i0 + nc)
        m = i1 - i0
        chime_l[i0:i1] += bell[:m] * (0.5 - 0.45 * pan)
        chime_r[i0:i1] += bell[:m] * (0.5 + 0.45 * pan)

    # 4. Butterfly Flutter & Ascending Harp Arpeggio (11.0s - 17.5s)
    flutter_env = smoothstep(11.0, 12.2, t) * (1.0 - smoothstep(15.2, 17.5, t))
    wing_pulse = 0.5 + 0.5 * np.sin(2.0 * np.pi * 8.0 * t)
    flutter_noise = bandpass(rng.normal(0.0, 1.0, N), 900.0, 2800.0, 2)
    flutter_l = flutter_noise * wing_pulse * flutter_env * 0.09
    flutter_r = np.roll(flutter_noise, 400) * wing_pulse * flutter_env * 0.09

    harp_notes = [
        523.25, 587.33, 659.25, 739.99, 783.99,
        987.77, 1046.50, 1174.66, 1318.51, 1479.98, 1567.98,
    ]
    for k, f0 in enumerate(harp_notes):
        t0 = 11.6 + k * 0.36
        i0 = int(t0 * SR)
        nc = int(1.8 * SR)
        tc = np.arange(nc) / SR
        env_h = np.exp(-tc * 3.2) * (1.0 - np.exp(-tc * 200.0))
        sig_h = (
            0.75 * np.sin(2.0 * np.pi * f0 * tc)
            + 0.25 * np.sin(4.0 * np.pi * f0 * tc) * np.exp(-tc * 2.5)
        ) * env_h * 0.10
        pan = np.sin(k * 0.9) * 0.5
        i1 = min(N, i0 + nc)
        m = i1 - i0
        chime_l[i0:i1] += sig_h[:m] * (0.5 - 0.4 * pan)
        chime_r[i0:i1] += sig_h[:m] * (0.5 + 0.4 * pan)

    # 5. Deep Sky-Whale Resonance & Golden-Hour Orchestral Swell (16.0s - 26.5s)
    whale_l = np.zeros(N)
    whale_r = np.zeros(N)
    whale_calls = [
        (17.8, 3.4, 110.0, 74.0, -0.25),
        (21.4, 3.8, 130.8, 82.4, 0.25),
    ]
    for t0, wdur, f_start, f_end, pan in whale_calls:
        i0 = int(t0 * SR)
        nw = int(wdur * SR)
        tw = np.arange(nw) / SR
        freq = f_start + (f_end - f_start) * smoothstep(0.2, wdur - 0.3, tw) + 1.8 * np.sin(2.0 * np.pi * 2.2 * tw)
        phase = 2.0 * np.pi * np.cumsum(freq) / SR
        env_w = np.sin(np.pi * np.clip(tw / wdur, 0.0, 1.0)) ** 1.4
        call = (
            0.65 * np.sin(phase)
            + 0.175 * np.sin(2.0 * phase)
            + 0.048 * np.sin(3.0 * phase)
        ) * env_w * 0.22
        i1 = min(N, i0 + nw)
        m = i1 - i0
        whale_l[i0:i1] += call[:m] * (0.5 - 0.35 * pan)
        whale_r[i0:i1] += call[:m] * (0.5 + 0.35 * pan)

    orch_env = smoothstep(15.5, 20.5, t) * (1.0 - smoothstep(23.5, 27.2, t))
    orch_freqs = [130.81, 196.00, 329.63, 392.00, 493.88, 587.33]
    orch_l = np.zeros(N)
    orch_r = np.zeros(N)
    for idx, f in enumerate(orch_freqs):
        sig_l = np.zeros(N)
        sig_r = np.zeros(N)
        for h in range(1, 6):
            w_h = 1.0 / (h ** 1.45)
            sig_l += w_h * np.sin(2.0 * np.pi * f * h * (1.0 - 0.002 * (idx % 3 + 1)) * t + h * 0.3)
            sig_r += w_h * np.sin(2.0 * np.pi * f * h * (1.0 + 0.002 * (idx % 3 + 1)) * t + h * 0.7)
        pan = -0.45 + 0.9 * (idx / (len(orch_freqs) - 1))
        orch_l += sig_l * (0.5 - 0.35 * pan) * 0.055
        orch_r += sig_r * (0.5 + 0.35 * pan) * 0.055
    orch_l = lowpass(orch_l, 2600.0, 2) * orch_env
    orch_r = lowpass(orch_r, 2600.0, 2) * orch_env

    # 6. Final Cosmic Horizon Chord & "Gemini 4 Hydrogen" Arrival (28.5s - 32.0s)
    final_env = smoothstep(28.5, 29.4, t) * (1.0 - smoothstep(30.8, 32.0, t))
    fin_freqs = [65.41, 98.00, 130.81, 164.81, 196.00, 246.94, 293.66, 369.99, 392.00, 523.25]
    fin_l = np.zeros(N)
    fin_r = np.zeros(N)
    for idx, f in enumerate(fin_freqs):
        s1 = np.sin(2.0 * np.pi * f * 0.9985 * t) + 0.2 * np.sin(4.0 * np.pi * f * 0.9985 * t)
        s2 = np.sin(2.0 * np.pi * f * 1.0015 * t) + 0.2 * np.sin(4.0 * np.pi * f * 1.0015 * t)
        pan = -0.4 + 0.8 * (idx / (len(fin_freqs) - 1))
        fin_l += s1 * (0.5 - 0.3 * pan) * 0.065
        fin_r += s2 * (0.5 + 0.3 * pan) * 0.065
    fin_l *= final_env
    fin_r *= final_env

    i0 = int(29.0 * SR)
    tc = np.arange(N - i0) / SR
    spark_env = np.exp(-tc * 1.1) * (1.0 - np.exp(-tc * 140.0))
    spark = (
        0.50 * np.sin(2.0 * np.pi * 1046.50 * tc)
        + 0.35 * np.sin(2.0 * np.pi * 1567.98 * tc)
        + 0.25 * np.sin(2.0 * np.pi * 2093.00 * tc)
    ) * spark_env * 0.14
    fin_l[i0:] += spark * 0.9
    fin_r[i0:] += spark * 1.1

    # Mix & Reverb
    mix_l = sub * nebula_env + pad_l * nebula_env + ocean_l * ocean_env + chime_l + flutter_l + whale_l + orch_l + fin_l
    mix_r = sub * nebula_env + pad_r * nebula_env + ocean_r * ocean_env + chime_r + flutter_r + whale_r + orch_r + fin_r

    stereo = stereo_reverb(np.stack([mix_l, mix_r], axis=1), wet=0.38)
    master_fade = smoothstep(0.0, 0.35, t) * (1.0 - smoothstep(31.2, 32.0, t))
    stereo *= master_fade[:, None]

    # Soft-knee limiter + normalize to -1.0 dBFS (zero clipping)
    stereo = np.tanh(stereo * 1.05) / np.tanh(1.05)
    peak = np.max(np.abs(stereo))
    if peak > 0.0:
        stereo *= 0.89 / peak

    pcm = np.clip(np.round(stereo * 32767.0), -32767, 32767).astype(np.int16)
    with wave.open("soundtrack.wav", "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    print(f"Wrote soundtrack.wav: {len(pcm)} frames @ {SR}Hz, peak={np.max(np.abs(stereo)):.3f}")


if __name__ == "__main__":
    main()