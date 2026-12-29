#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram


def load_signal(path: Path, dtype_name: str, fs_arg: float | None):
    suffix = path.suffix.lower()

    if suffix == ".wav":
        fs_wav, data = wavfile.read(path)
        fs = fs_arg if fs_arg is not None else float(fs_wav)
        if np.issubdtype(data.dtype, np.integer):
            info = np.iinfo(data.dtype)
            data = data.astype(np.float32) / max(abs(info.min), info.max)
        else:
            data = data.astype(np.float32)
        if data.ndim == 2:
            data = data[:, 0]  # ステレオならch0を使用
        return data, fs, False

    if fs_arg is None:
        raise ValueError("RAW/File Sink 入力では --fs が必須です。")

    dtype_map = {
        "cf32": np.complex64,
        "fc32": np.complex64,
        "f32": np.float32,
        "s16": np.int16,
        "u8": np.uint8,
    }

    if dtype_name == "auto":
        inferred = dtype_map.get(suffix.lstrip("."))
        if inferred is None:
            raise ValueError(f"拡張子 '{suffix}' から型を判定できません。--dtype を指定してください。")
        dtype = inferred
    else:
        if dtype_name not in dtype_map:
            raise ValueError(f"未対応の --dtype: {dtype_name}")
        dtype = dtype_map[dtype_name]

    data = np.fromfile(path, dtype=dtype)
    if dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif dtype == np.uint8:
        data = (data.astype(np.float32) - 128.0) / 128.0

    is_complex = np.issubdtype(data.dtype, np.complexfloating)
    return data, fs_arg, is_complex


def main():
    parser = argparse.ArgumentParser(description="Compute and plot STFT spectrogram from a file.")
    parser.add_argument("input_file", type=Path, help="Input file (.cf32, .f32, .wav, etc.)")
    parser.add_argument("--fs", type=float, default=None, help="Sampling rate in Hz (required for raw files)")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "cf32", "fc32", "f32", "s16", "u8"],
        help="Sample format for raw files (default: auto from extension)",
    )
    parser.add_argument("--nperseg", type=int, default=256, help="STFT window length (default: 256)")
    parser.add_argument("--noverlap", type=int, default=None, help="Overlap samples (default: 7/8 of nperseg)")
    parser.add_argument("--tmin", type=float, default=None, help="Start time in seconds for display")
    parser.add_argument("--tmax", type=float, default=None, help="End time in seconds for display")
    parser.add_argument("--fc", type=float, default=0.0, help="Center frequency offset in Hz for display")
    parser.add_argument("--fmin", type=float, default=None, help="Min display frequency in Hz (after --fc)")
    parser.add_argument("--fmax", type=float, default=None, help="Max display frequency in Hz (after --fc)")
    parser.add_argument("--vmin", type=float, default=-100.0, help="Color scale min in dB")
    parser.add_argument("--vmax", type=float, default=0.0, help="Color scale max in dB")
    parser.add_argument("--out", type=Path, default=None, help="Save PNG instead of opening GUI window")
    parser.add_argument("--time-unit", choices=["ms", "s"], default="ms")
    parser.add_argument("--freq-unit", choices=["kHz", "Hz"], default="kHz")
    args = parser.parse_args()

    if args.tmin is not None and args.tmax is not None and args.tmin >= args.tmax:
        raise ValueError("--tmin は --tmax より小さい値を指定してください。")
    if args.fmin is not None and args.fmax is not None and args.fmin >= args.fmax:
        raise ValueError("--fmin は --fmax より小さい値を指定してください。")

    x, fs, is_complex = load_signal(args.input_file, args.dtype, args.fs)
    if x.size == 0:
        raise RuntimeError("入力ファイルが空です。")

    noverlap = args.noverlap if args.noverlap is not None else int(args.nperseg * 7 // 8)
    if noverlap >= args.nperseg:
        raise ValueError("--noverlap は --nperseg より小さくしてください。")

    f, t, Sxx = spectrogram(
        x,
        fs=fs,
        nperseg=args.nperseg,
        noverlap=noverlap,
        return_onesided=not is_complex,
    )

    if is_complex:
        f = np.fft.fftshift(f)
        Sxx = np.fft.fftshift(Sxx, axes=0)

    db = 10.0 * np.log10(Sxx + 1e-12)

    t_mask = np.ones_like(t, dtype=bool)
    if args.tmin is not None:
        t_mask &= t >= args.tmin
    if args.tmax is not None:
        t_mask &= t <= args.tmax

    t = t[t_mask]
    db = db[:, t_mask]
    if t.size == 0:
        raise RuntimeError("指定した --tmin / --tmax の範囲にSTFTフレームが存在しません。")

    f_disp = f + args.fc
    f_mask = np.ones_like(f_disp, dtype=bool)
    if args.fmin is not None:
        f_mask &= f_disp >= args.fmin
    if args.fmax is not None:
        f_mask &= f_disp <= args.fmax

    f_disp = f_disp[f_mask]
    db = db[f_mask, :]
    if f_disp.size == 0:
        raise RuntimeError("指定した --fmin / --fmax の範囲に周波数ビンが存在しません。")

    t_scale = 1e3 if args.time_unit == "ms" else 1.0
    f_scale = 1e3 if args.freq_unit == "kHz" else 1.0

    fig, ax = plt.subplots(figsize=(9, 4.8))
    mesh = ax.pcolormesh(
        t * t_scale,
        f_disp / f_scale,
        db,
        shading="auto",
        vmin=args.vmin,
        vmax=args.vmax,
    )

    notes = []
    if args.tmin is not None or args.tmax is not None:
        t0 = args.tmin if args.tmin is not None else t[0]
        t1 = args.tmax if args.tmax is not None else t[-1]
        notes.append(f"t=[{t0:.3f}, {t1:.3f}]s")
    if args.fmin is not None or args.fmax is not None:
        f0 = args.fmin if args.fmin is not None else f_disp[0]
        f1 = args.fmax if args.fmax is not None else f_disp[-1]
        notes.append(f"f=[{f0/1e3:.2f}, {f1/1e3:.2f}]kHz")
    range_note = (", " + ", ".join(notes)) if notes else ""

    ax.set_title(f"STFT: {args.input_file.name} (fs={fs/1e3:.1f} kHz, nperseg={args.nperseg}{range_note})")
    ax.set_xlabel(f"Time [{args.time_unit}]")
    ax.set_ylabel(f"Frequency [{args.freq_unit}]")
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("Power [dB]")
    fig.tight_layout()

    if args.out is not None:
        fig.savefig(args.out, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()
