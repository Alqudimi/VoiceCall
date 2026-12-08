"""Strict real-time speaker isolation: speech-only VAD, proximity gate, and voiceprint lock.

Designed to run on 16 kHz mono 160 ms blocks in < 2 ms with zero external
model downloads, ensuring that only the primary close speaker is forwarded to
RVC while rejecting background noise, distant voices, other speakers, and
speaker-to-mic self-echo.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import librosa
import numpy as np

_SR = 16_000
_N_FFT = 512
_HOP = 160
_N_MFCC_V2 = 16   # c1..c15 (core vocal-tract timbre, fmax=4200 Hz)
_N_MFCC_V1 = 24   # legacy c1..c23 profile compatibility
_CENTROID_K = 16


@dataclass
class SpeechAnalysis:
    speech_db: float
    speech_ratio: float
    flatness: float
    harmonicity: float
    zcr: float
    f0_hz: float
    mfcc_vec: np.ndarray


@dataclass
class SpeakerProfile:
    centroids: np.ndarray  # (K, 15) v2 or (K, 23) legacy L2-normalized MFCC centroids
    f0_hz: float
    ref_db: float
    version: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "centroids": self.centroids.tolist(),
            "f0_hz": float(self.f0_hz),
            "ref_db": float(self.ref_db),
            "version": int(self.version),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpeakerProfile:
        centroids = np.asarray(data["centroids"], dtype=np.float32)
        if centroids.ndim != 2 or centroids.shape[0] == 0 or centroids.shape[1] not in (_N_MFCC_V2 - 1, _N_MFCC_V1 - 1):
            raise ValueError("invalid speaker profile centroids shape")
        norms = np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9
        inferred_ver = 2 if centroids.shape[1] == (_N_MFCC_V2 - 1) else 1
        return cls(
            centroids=centroids / norms,
            f0_hz=float(data.get("f0_hz", 0.0)),
            ref_db=float(data.get("ref_db", -24.0)),
            version=int(data.get("version", inferred_ver)),
        )


def _cosine_max(vec: np.ndarray, bank: np.ndarray) -> float:
    if bank.size == 0:
        return 0.0
    v = vec / (np.linalg.norm(vec) + 1e-9)
    sims = bank @ v
    return float(np.max(sims))


def _cosine_percentile(frames: np.ndarray, bank: np.ndarray, q: float = 75.0) -> float:
    if frames.size == 0 or bank.size == 0:
        return 0.0
    fn = frames / (np.linalg.norm(frames, axis=1, keepdims=True) + 1e-9)
    sims = np.max(fn @ bank.T, axis=1)
    return float(np.percentile(sims, q))


def _frame_mfcc(
    wav_16k: np.ndarray,
    n_mfcc: int = _N_MFCC_V2,
    fmax: float = 4200.0,
    active_only: bool = False,
) -> np.ndarray:
    """Return (T, n_mfcc-1) MFCC frames (c1..cN, energy c0 excluded)."""
    if wav_16k.shape[0] < _N_FFT:
        wav_16k = np.pad(wav_16k, (0, _N_FFT - wav_16k.shape[0]))
    fmin = 100.0 if fmax <= 4500.0 else 80.0
    mel = librosa.feature.melspectrogram(
        y=wav_16k, sr=_SR, n_fft=_N_FFT, hop_length=_HOP,
        n_mels=40, fmin=fmin, fmax=fmax, center=False,
    )
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel + 1e-10), n_mfcc=n_mfcc)[1:].T.astype(np.float32)
    if active_only and mfcc.shape[0] > 1:
        frames = librosa.util.frame(wav_16k, frame_length=_N_FFT, hop_length=_HOP)
        n_f = min(frames.shape[1], mfcc.shape[0])
        frm_rms = np.sqrt(np.mean(frames[:, :n_f] ** 2, axis=0) + 1e-12)
        keep = frm_rms >= max(0.32 * float(np.max(frm_rms)), 0.006)
        if np.any(keep):
            mfcc = mfcc[:n_f][keep]
    return mfcc


def analyze_block(wav_16k: np.ndarray) -> SpeechAnalysis:
    """Extract fast speech-VAD and speaker-timbre features from a 16 kHz block."""
    x = np.asarray(wav_16k, dtype=np.float32)
    if x.shape[0] < _N_FFT:
        x = np.pad(x, (0, _N_FFT - x.shape[0]))

    win = np.hanning(_N_FFT).astype(np.float32)
    frames = librosa.util.frame(x, frame_length=_N_FFT, hop_length=_HOP)
    spec = np.abs(np.fft.rfft(frames * win[:, None], axis=0)) ** 2
    freqs = np.fft.rfftfreq(_N_FFT, 1.0 / _SR)
    speech_mask = (freqs >= 120.0) & (freqs <= 3800.0)

    total_e = float(np.sum(spec)) + 1e-12
    speech_e = float(np.sum(spec[speech_mask]))
    speech_ratio = speech_e / total_e

    # Speech-band RMS in dBFS (approx. scaled consistently with full-band RMS)
    mean_frame_power = float(np.mean(np.sum(spec[speech_mask], axis=0))) / ((_N_FFT * _N_FFT) / 4.0)
    speech_rms = float(np.sqrt(max(mean_frame_power, 1e-18)))
    # Fallback / blend with time-domain RMS for consistent dB calibration
    td_rms = float(np.sqrt(np.mean(x ** 2) + 1e-18))
    eff_rms = min(td_rms, max(td_rms * np.sqrt(max(speech_ratio, 0.0)), speech_rms))
    speech_db = float(20.0 * np.log10(eff_rms + 1e-9))

    p_sp = spec[speech_mask] + 1e-12
    flatness = float(np.mean(np.exp(np.mean(np.log(p_sp), axis=0)) / np.mean(p_sp, axis=0)))

    zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))))

    # Unbiased autocorrelation harmonicity & octave-safe F0 in 57..457 Hz
    seg = x[:min(1600, x.shape[0])]
    seg = seg - float(np.mean(seg))
    n_seg = seg.shape[0]
    ac = np.correlate(seg, seg, mode="full")[n_seg - 1 :]
    counts = np.arange(n_seg, 0, -1, dtype=np.float32)
    ac_u = ac / np.maximum(counts, 1.0)
    ac0 = float(ac_u[0]) + 1e-12
    lo_lag, hi_lag = 35, min(280, ac_u.shape[0] - 1)
    if hi_lag > lo_lag:
        sub = ac_u[lo_lag:hi_lag] / ac0
        best_idx = int(np.argmax(sub))
        harmonicity = float(min(1.0, sub[best_idx]))
        if harmonicity >= 0.30:
            lag = lo_lag + best_idx
            # Prefer true subharmonic period over 2x/3x/4x formant harmonics
            for mult in (4, 3, 2):
                cand = lag * mult
                if cand + 4 < hi_lag:
                    win_lo = max(lo_lag, cand - 4)
                    win_hi = min(hi_lag, cand + 5)
                    sub_peak = int(np.argmax(ac_u[win_lo:win_hi]))
                    cand_lag = win_lo + sub_peak
                    if (ac_u[cand_lag] / ac0) >= 0.75 * harmonicity:
                        lag = cand_lag
                        break
            f0_hz = float(_SR / lag)
        else:
            f0_hz = 0.0
    else:
        harmonicity = 0.0
        f0_hz = 0.0

    mfccs = _frame_mfcc(x, n_mfcc=_N_MFCC_V2, fmax=4200.0, active_only=True)
    mfcc_vec = np.mean(mfccs, axis=0)
    return SpeechAnalysis(
        speech_db=speech_db,
        speech_ratio=speech_ratio,
        flatness=flatness,
        harmonicity=harmonicity,
        zcr=zcr,
        f0_hz=f0_hz,
        mfcc_vec=mfcc_vec,
    )


def _is_octave_multiple(ratio: float) -> bool:
    """True when ratio looks like a 0.5x, 2x, or 3x F0 octave tracker jump."""
    return (
        abs(ratio - 0.5) <= 0.06
        or abs(ratio - 2.0) <= 0.10
        or abs(ratio - 3.0) <= 0.15
        or abs(ratio - (1.0 / 3.0)) <= 0.05
    )


def _cluster_centroids(frames: np.ndarray, k: int = _CENTROID_K) -> np.ndarray:
    norms = frames / (np.linalg.norm(frames, axis=1, keepdims=True) + 1e-9)
    if norms.shape[0] <= k:
        return norms.astype(np.float32)
    centroids = [norms[0]]
    for _ in range(k - 1):
        sims = norms @ np.stack(centroids).T
        best = np.max(sims, axis=1)
        centroids.append(norms[int(np.argmin(best))])
    bank = np.stack(centroids)
    for _ in range(3):
        assign = np.argmax(norms @ bank.T, axis=1)
        updated = []
        for j in range(bank.shape[0]):
            members = norms[assign == j]
            c = np.mean(members, axis=0) if members.shape[0] else bank[j]
            updated.append(c / (np.linalg.norm(c) + 1e-9))
        bank = np.stack(updated)
    return bank.astype(np.float32)


def build_speaker_profile(wav_16k: np.ndarray, min_voiced_blocks: int = 3) -> SpeakerProfile:
    """Build a multi-centroid speaker voiceprint from a 16 kHz enrollment recording."""
    x = np.asarray(wav_16k, dtype=np.float32)
    block_len = 2560  # 160 ms
    voiced_mfccs: list[np.ndarray] = []
    f0s: list[float] = []
    dbs: list[float] = []
    for start in range(0, max(1, x.shape[0] - block_len + 1), block_len):
        blk = x[start : start + block_len]
        if blk.shape[0] < _N_FFT:
            continue
        a = analyze_block(blk)
        if (
            a.speech_db > -48.0
            and a.speech_ratio >= 0.48
            and a.flatness <= 0.32
            and a.harmonicity >= 0.30
            and a.zcr <= 0.55
        ):
            voiced_mfccs.append(_frame_mfcc(blk, n_mfcc=_N_MFCC_V2, fmax=4200.0, active_only=True))
            dbs.append(a.speech_db)
            if a.f0_hz > 0.0:
                f0s.append(a.f0_hz)
    if len(voiced_mfccs) < min_voiced_blocks:
        raise ValueError(
            "لم يُلتقط كلام واضح كافٍ لبناء بصمة الصوت — تكلّم بوضوح قرب الميكروفون لمدة 3 ثوانٍ."
        )
    all_frames = np.concatenate(voiced_mfccs, axis=0)
    centroids = _cluster_centroids(all_frames, k=_CENTROID_K)
    f0_med = float(np.median(f0s)) if f0s else 0.0
    ref_db = float(np.clip(np.percentile(dbs, 75), -36.0, -12.0))
    return SpeakerProfile(centroids=centroids, f0_hz=f0_med, ref_db=ref_db, version=2)


def verify_speaker_match(
    wav_16k: np.ndarray,
    profile: SpeakerProfile | dict[str, Any],
    min_voiced_blocks: int = 2,
) -> dict[str, Any]:
    """Verify whether a 16 kHz confirmation clip matches a candidate voiceprint."""
    sp = profile if isinstance(profile, SpeakerProfile) else SpeakerProfile.from_dict(profile)
    x = np.asarray(wav_16k, dtype=np.float32)
    block_len = 2560  # 160 ms
    n_mfcc = _N_MFCC_V1 if sp.centroids.shape[1] == (_N_MFCC_V1 - 1) else _N_MFCC_V2
    fmax = 7200.0 if n_mfcc == _N_MFCC_V1 else 4200.0

    guard = SpeakerGuard()
    guard.set_profile(sp)

    sims: list[float] = []
    f0s: list[float] = []
    accepted = 0
    last_reason = "other_speaker"

    for start in range(0, max(1, x.shape[0] - block_len + 1), block_len):
        blk = x[start : start + block_len]
        if blk.shape[0] < _N_FFT:
            continue
        a = analyze_block(blk)
        if not (
            a.speech_db > -48.0
            and a.speech_ratio >= 0.48
            and a.flatness <= 0.32
            and a.harmonicity >= 0.30
            and a.zcr <= 0.55
        ):
            continue
        active_frames = _frame_mfcc(blk, n_mfcc=n_mfcc, fmax=fmax, active_only=True)
        cur_vec = a.mfcc_vec if n_mfcc == _N_MFCC_V2 else np.mean(active_frames, axis=0)
        sim = max(
            _cosine_percentile(active_frames, sp.centroids, 75.0),
            _cosine_max(cur_vec, sp.centroids),
        )
        sims.append(sim)
        if a.f0_hz > 0.0:
            f0s.append(a.f0_hz)
        ok, reason = guard.evaluate(blk, threshold_db=-48.0, strict=True, voiceprint=True)
        if ok:
            accepted += 1
        else:
            last_reason = reason

    if len(sims) < min_voiced_blocks:
        return {
            "matched": False,
            "score": 0.0,
            "accept_ratio": 0.0,
            "f0_hz": 0.0,
            "reason": "no_speech",
            "message": "لم يُلتقط كلام واضح كافٍ للتأكيد — تكلّم بوضوح قرب الميكروفون.",
        }

    avg_sim = float(np.mean(sims))
    accept_ratio = accepted / len(sims)
    f0_med = float(np.median(f0s)) if f0s else 0.0
    matched = accept_ratio >= 0.75 and avg_sim >= 0.84
    return {
        "matched": bool(matched),
        "score": round(avg_sim, 4),
        "accept_ratio": round(float(accept_ratio), 3),
        "f0_hz": round(f0_med, 1),
        "reason": "matched" if matched else last_reason,
        "message": (
            "تطابقت البصمة الصوتية بنجاح."
            if matched
            else "لم تتطابق البصمة الصوتية — حاول التحدث بنفس نبرتك الطبيعية قرب الميكروفون."
        ),
    }


class SpeakerGuard:
    """Per-session speech-only + proximity + voiceprint verifier."""

    def __init__(self) -> None:
        self.profile: SpeakerProfile | None = None
        self.noise_floor_db: float = -58.0
        self.speaker_ref_db: float | None = None
        self._hold_blocks: int = 0
        self._other_streak: int = 0
        self._auto_frames: list[np.ndarray] = []
        self._auto_f0s: list[float] = []
        self._auto_dbs: list[float] = []
        self._cloned_centroids: deque[np.ndarray] = deque(maxlen=16)
        self._session_centroids: deque[np.ndarray] = deque(maxlen=6)
        self._recent_mfccs: deque[np.ndarray] = deque(maxlen=4)
        self.last_reason: str = "silence"

    def reset(self) -> None:
        self._hold_blocks = 0
        self._other_streak = 0
        self._recent_mfccs.clear()
        self._cloned_centroids.clear()
        self._session_centroids.clear()
        self.last_reason = "silence"

    def set_profile(self, profile: SpeakerProfile | dict[str, Any] | None) -> None:
        if profile is None:
            self.clear_profile()
            return
        self.profile = profile if isinstance(profile, SpeakerProfile) else SpeakerProfile.from_dict(profile)
        self.speaker_ref_db = self.profile.ref_db
        self._other_streak = 0
        self._session_centroids.clear()
        self._auto_frames.clear()
        self._auto_f0s.clear()
        self._auto_dbs.clear()

    def clear_profile(self) -> None:
        self.profile = None
        self.speaker_ref_db = None
        self._other_streak = 0
        self._session_centroids.clear()
        self._auto_frames.clear()
        self._auto_f0s.clear()
        self._auto_dbs.clear()

    def _feature_spec(self) -> tuple[int, float]:
        if self.profile is not None and self.profile.centroids.shape[1] == (_N_MFCC_V1 - 1):
            return _N_MFCC_V1, 7200.0
        return _N_MFCC_V2, 4200.0

    def record_output(self, audio_tgt_sr: np.ndarray, tgt_sr: int) -> None:
        """Store MFCC signature of recent converted output to detect speaker feedback."""
        if audio_tgt_sr.size == 0 or tgt_sr <= 0:
            return
        if tgt_sr != _SR:
            n_out = max(1, round(audio_tgt_sr.shape[0] * _SR / tgt_sr))
            idx = np.linspace(0.0, audio_tgt_sr.shape[0] - 1, n_out)
            wav_16k = np.interp(idx, np.arange(audio_tgt_sr.shape[0]), audio_tgt_sr).astype(np.float32)
        else:
            wav_16k = audio_tgt_sr.astype(np.float32, copy=False)
        if np.sqrt(np.mean(wav_16k ** 2)) < 0.01:
            return
        n_mfcc, fmax = self._feature_spec()
        vec = np.mean(_frame_mfcc(wav_16k, n_mfcc=n_mfcc, fmax=fmax, active_only=True), axis=0)
        norm_vec = (vec / (np.linalg.norm(vec) + 1e-9)).astype(np.float32)
        if self._cloned_centroids and self._cloned_centroids[0].shape[0] != norm_vec.shape[0]:
            self._cloned_centroids.clear()
        self._cloned_centroids.append(norm_vec)

    def _reject(self, reason: str) -> tuple[bool, str]:
        self._hold_blocks = 0
        self._recent_mfccs.clear()
        if reason != "other_speaker":
            self._other_streak = 0
        self.last_reason = reason
        return False, reason

    def evaluate(
        self,
        block_16k: np.ndarray,
        threshold_db: float,
        strict: bool = True,
        voiceprint: bool = True,
    ) -> tuple[bool, str]:
        if not strict:
            self.last_reason = "ok"
            return True, "ok"

        a = analyze_block(block_16k)

        # 1) Non-speech noise rejection (fans, claps, knocks, hiss, static, rumble)
        is_speech_shape = (
            a.speech_ratio >= 0.50
            and a.flatness <= 0.30
            and a.zcr <= 0.55
        )
        if not is_speech_shape:
            if a.speech_db < -28.0:
                self.noise_floor_db = float(min(-40.0, 0.9 * self.noise_floor_db + 0.1 * a.speech_db))
            if self._hold_blocks > 0 and a.speech_db >= threshold_db - 8.0 and a.speech_ratio >= 0.35:
                # brief fricative/consonant mid-word: allow hold to decay gradually
                self._hold_blocks -= 1
                self.last_reason = "ok"
                return True, "ok"
            return self._reject("noise" if a.speech_db >= threshold_db else "silence")

        # 2) Proximity + noise-floor gate
        prox_floor = (self.speaker_ref_db - 18.0) if (voiceprint and self.speaker_ref_db is not None) else -60.0
        open_db = max(float(threshold_db), self.noise_floor_db + 10.0, prox_floor)
        close_db = open_db - 7.0

        is_opening = self._hold_blocks == 0
        if is_opening:
            if a.speech_db < open_db:
                if a.speech_db < open_db - 4.0:
                    self.noise_floor_db = float(min(-40.0, 0.9 * self.noise_floor_db + 0.1 * a.speech_db))
                return self._reject("far_voice" if a.speech_db >= float(threshold_db) - 5.0 else "silence")
            if a.harmonicity < 0.32:
                return self._reject("noise")
        else:
            if a.speech_db < close_db:
                self._hold_blocks -= 1
                if self._hold_blocks == 0:
                    return self._reject("silence")
                self.last_reason = "ok"
                return True, "ok"

        # 3) Speaker voiceprint verification (skipped completely when voiceprint=False)
        if voiceprint:
            n_mfcc, fmax = self._feature_spec()
            if n_mfcc == _N_MFCC_V2:
                active_frames = _frame_mfcc(block_16k, n_mfcc=_N_MFCC_V2, fmax=4200.0, active_only=True)
                cur_vec = a.mfcc_vec
            else:
                active_frames = _frame_mfcc(block_16k, n_mfcc=_N_MFCC_V1, fmax=7200.0, active_only=True)
                cur_vec = np.mean(active_frames, axis=0)

            if self._recent_mfccs and self._recent_mfccs[0].shape[0] != cur_vec.shape[0]:
                self._recent_mfccs.clear()
            self._recent_mfccs.append(cur_vec)
            rolling_vec = np.mean(np.stack(list(self._recent_mfccs)), axis=0)

            if self.profile is not None:
                bank = self.profile.centroids
                if self._session_centroids and self._session_centroids[0].shape[0] == bank.shape[1]:
                    bank = np.vstack([bank, np.stack(list(self._session_centroids))])

                sim_frames = _cosine_percentile(active_frames, bank, 75.0)
                sim_cur = _cosine_max(cur_vec, bank)
                sim_roll = _cosine_max(rolling_vec, bank)
                sim = max(sim_frames, sim_cur, sim_roll)

                # Pitch band check: never override a strong timbre match, and ignore octave tracker jumps
                if self.profile.f0_hz > 0.0 and a.f0_hz > 0.0 and a.harmonicity >= 0.44 and sim < 0.88:
                    ratio = a.f0_hz / self.profile.f0_hz
                    octave_jump = _is_octave_multiple(ratio)
                    if (not octave_jump and (ratio < 0.50 or ratio > 1.95) and sim < 0.85) or (octave_jump and sim < 0.77):
                        self._other_streak += 1
                        return self._reject("other_speaker")

                # Self-echo check against recent cloned output
                if self._cloned_centroids and self._cloned_centroids[0].shape[0] == cur_vec.shape[0] and a.harmonicity >= 0.35:
                    echo_bank = np.stack(list(self._cloned_centroids))
                    echo_sim = _cosine_max(cur_vec, echo_bank)
                    if echo_sim > sim + 0.04 and sim < 0.90:
                        return self._reject("self_echo")

                open_sim = 0.79 if n_mfcc == _N_MFCC_V2 else 0.82
                hold_sim = 0.72 if n_mfcc == _N_MFCC_V2 else 0.75

                if is_opening:
                    if sim < open_sim:
                        # On borderline weakly-voiced consonant onset, require 2nd confirmation
                        if sim >= open_sim - 0.04 and a.harmonicity < 0.42 and self._other_streak == 0:
                            self._other_streak += 1
                        else:
                            self._other_streak += 1
                            return self._reject("other_speaker")
                    else:
                        self._other_streak = 0
                else:
                    if sim < hold_sim:
                        self._other_streak += 1
                        if self._other_streak >= 2 or sim < hold_sim - 0.08:
                            return self._reject("other_speaker")
                    else:
                        self._other_streak = 0

                # Online session adaptation for high-confidence primary speech (never mutates saved profile)
                if sim >= 0.86 and a.harmonicity >= 0.45:
                    norm_cur = (cur_vec / (np.linalg.norm(cur_vec) + 1e-9)).astype(np.float32)
                    self._session_centroids.append(norm_cur)
            else:
                # Auto-lock onto the first close voiced speaker after ~0.8s (5 voiced blocks)
                if a.harmonicity >= 0.34:
                    self._auto_frames.append(active_frames)
                    self._auto_dbs.append(a.speech_db)
                    if a.f0_hz > 0.0:
                        self._auto_f0s.append(a.f0_hz)
                    if len(self._auto_frames) >= 5:
                        all_f = np.concatenate(self._auto_frames, axis=0)
                        self.profile = SpeakerProfile(
                            centroids=_cluster_centroids(all_f, k=_CENTROID_K),
                            f0_hz=float(np.median(self._auto_f0s)) if self._auto_f0s else 0.0,
                            ref_db=float(np.clip(np.percentile(self._auto_dbs, 75), -36.0, -12.0)),
                            version=2,
                        )
                        self.speaker_ref_db = self.profile.ref_db
                        self._auto_frames.clear()
                        self._auto_f0s.clear()
                        self._auto_dbs.clear()

        # Accepted close primary speaker
        self._hold_blocks = 2  # ~320 ms hold across brief consonants/syllable dips
        if a.speech_db >= open_db and a.harmonicity >= 0.35:
            if self.speaker_ref_db is None:
                self.speaker_ref_db = float(np.clip(a.speech_db, -36.0, -12.0))
            else:
                self.speaker_ref_db = float(np.clip(0.92 * self.speaker_ref_db + 0.08 * a.speech_db, -36.0, -12.0))
        self.last_reason = "ok"
        return True, "ok"
