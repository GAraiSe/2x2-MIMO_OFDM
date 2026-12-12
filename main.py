#!/usr/bin/env python3
"""
main.py — Điều phối mô phỏng Đề 8: 2x2 MIMO-OFDM | 16-QAM Gray | SFBC | MMSE (kênh Rayleigh đa đường + AWGN)

CÁCH CHẠY LẠI (mọi tham số nằm trong config.py)
    python main.py                      # selftest tích hợp -> sweep đầy đủ -> CSV + JSON + đồ thị
    python main.py --selftest           # chỉ chạy bộ kiểm thử tích hợp (vài giây)
    python main.py --quick --no-show    # chạy thử nhanh để kiểm tra đường ống
    python main.py --profile flat       # kênh đối chứng: "main" | "flat" | "long"
    python main.py --jobs 4             # chạy song song theo điểm Eb/N0 (kết quả KHÔNG đổi theo --jobs)

HỢP ĐỒNG GIAO DIỆN GIỮA CÁC MODULE (i = anten thu, j = anten phát, k = sóng mang, n = khối OFDM)
    modem.qam16_mod(bits[1D])                      -> s[1D]            (Es = 1)
    modem.qam16_demod(s[1D])                       -> bits[1D]
    sfbc.sfbc_encode(s[n, k])                      -> X[2, n, k]       (đã nhân 1/sqrt(2))
    ofdm.ofdm_mod(X[2, n, k], n_cp)                -> x[2, n*(N_FFT+N_CP)]
    channel.rayleigh_awgn_channel(x, snr_db, n_fft, n_taps[, n_cp, delays, powers])
                                                   -> (y[2, n*(N_FFT+N_CP)], H[2, 2, n, k])
    ofdm.ofdm_demod(y, n_fft=, n_cp=)              -> Y[2, n, k]
    equalizer.sfbc_mmse_decode(Y, H, noise_var)    -> z[n, k]          (đã chia g_i = [WG]_ii)
    equalizer.sfbc_zf_decode(Y, H)                 -> z[n, k]          (TUỲ CHỌN; thiếu thì bỏ qua ZF)
Quy ước: H_ij[k] = FFT thường (không ortho) của đáp ứng xung; nhiễu N0 tính từ Es = 1 danh định
và KHÔNG phụ thuộc hiện thực fading; mỗi khối OFDM có kênh độc lập; CSI hoàn hảo.
"""
import argparse
import csv
import inspect
import json
import os
import platform
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
from scipy.special import erfc

import config as C
from modem import qam16_mod, qam16_demod
from sfbc import sfbc_encode
from ofdm import ofdm_mod, ofdm_demod
from channel import rayleigh_awgn_channel
from equalizer import sfbc_mmse_decode

try:                                   # ZF là tuỳ chọn: có thì chạy song song với MMSE trên cùng dữ liệu/kênh/nhiễu
    from equalizer import sfbc_zf_decode
except ImportError:
    sfbc_zf_decode = None


# ==============================================================================
# 1. LÝ THUYẾT ĐỐI CHIẾU: 16-QAM Gray trên SISO-AWGN (kế hoạch mục 2.5)
# ==============================================================================
def q_func(x):
    """Hàm đuôi Gauss chuẩn Q(x)."""
    return 0.5 * erfc(np.asarray(x, dtype=float) / np.sqrt(2.0))


def theoretical_16qam_awgn(ebn0_db):
    """
    SER và BER CHÍNH XÁC của 16-QAM Gray trên AWGN, với A = sqrt(0.8 * Eb/N0), q = Q(A):
        SER = 3q - (9/4) q^2
        BER = (3/4) Q(A) + (1/2) Q(3A) - (1/4) Q(5A)
    (Bản cũ dùng SER ~ 3q và BER ~ SER/4: lệch rõ ở Eb/N0 thấp, vd 0 dB SER 0,557 thay vì 0,479.)
    """
    gamma_b = 10.0 ** (np.asarray(ebn0_db, dtype=float) / 10.0)
    A = np.sqrt(0.8 * gamma_b)
    q = q_func(A)
    ser = 3.0 * q - 2.25 * q ** 2
    ber = 0.75 * q_func(A) + 0.5 * q_func(3.0 * A) - 0.25 * q_func(5.0 * A)
    return ber, ser


# ==============================================================================
# 2. TIỆN ÍCH: kênh, đếm lỗi, cận tin cậy
# ==============================================================================
def build_channel_fn(profile):
    """
    Bọc rayleigh_awgn_channel theo profile. Chỉ truyền n_cp / delays / powers nếu hàm của thành viên 3
    nhận các tham số đó (tương thích chữ ký cũ). Profile không phải "tap liên tiếp, công suất đều"
    bắt buộc kênh phải nhận delays/powers — nếu không sẽ báo lỗi thay vì chạy sai kênh.
    """
    prof = C.CHANNEL_PROFILES[profile]
    delays, powers = tuple(prof["delays"]), tuple(prof["powers"])
    params = inspect.signature(rayleigh_awgn_channel).parameters
    extra = {}
    if "n_cp" in params:
        extra["n_cp"] = C.N_CP
    if "delays" in params and "powers" in params:
        extra["delays"], extra["powers"] = delays, powers
    else:
        contiguous = delays == tuple(range(len(delays))) and np.allclose(powers, 1.0 / len(powers))
        if not contiguous:
            raise RuntimeError(
                f"Profile '{profile}' có trễ/công suất tuỳ biến nhưng rayleigh_awgn_channel chưa nhận "
                f"'delays' và 'powers'. Đề nghị thành viên 3 bổ sung 2 tham số này."
            )

    def channel(tx_time, snr_db):
        return rayleigh_awgn_channel(tx_time, snr_db=snr_db, n_fft=C.N_FFT, n_taps=len(delays), **extra)

    return channel


def _block_errors(tx_bits, rx_bits, n_blocks, k_bits=C.K_BITS):
    """Số lỗi bit và lỗi ký hiệu theo TỪNG khối OFDM. Ánh xạ Gray là song ánh nên
    ký hiệu sai <=> có ít nhất 1 bit sai (không cần điều chế lại rồi so float)."""
    wrong = (np.asarray(tx_bits) != np.asarray(rx_bits).reshape(-1)).reshape(n_blocks, -1)
    bit_err = wrong.sum(axis=1)
    sym_err = wrong.reshape(n_blocks, -1, k_bits).any(axis=2).sum(axis=1)
    return bit_err, sym_err


def _std_err(s1, s2, n_blocks, per_block_norm):
    """Sai số chuẩn của tỉ lệ lỗi (các khối độc lập): sqrt(Var_khối / B) / (số bit|ký hiệu mỗi khối)."""
    if n_blocks < 2:
        return float("nan")
    var = max((s2 - s1 * s1 / n_blocks) / (n_blocks - 1), 0.0)
    return float(np.sqrt(var / n_blocks) / per_block_norm)


def _zero_error_upper_bound(n_blocks):
    """Cận trên 95% khi quan sát 0 lỗi trên B khối độc lập: 1 - 0,05^(1/B) (kế hoạch mục 5)."""
    return 1.0 - 0.05 ** (1.0 / n_blocks)


def _check_shapes(tx_grid, tx_time, rx_time, H, rx_grid):
    n, nf, blk = C.N_OFDM_PER_FRAME, C.N_FFT, C.N_FFT + C.N_CP
    expect = {
        "sfbc_encode  -> X": (tx_grid, (2, n, nf)),
        "ofdm_mod     -> x": (tx_time, (2, n * blk)),
        "channel      -> y": (rx_time, (2, n * blk)),
        "channel      -> H": (H, (2, 2, n, nf)),
        "ofdm_demod   -> Y": (rx_grid, (2, n, nf)),
    }
    for name, (arr, shape) in expect.items():
        if np.shape(arr) != shape:
            raise ValueError(f"Sai shape tại [{name}]: nhận {np.shape(arr)}, cần {shape}")


# ==============================================================================
# 3. MỘT ĐIỂM Eb/N0 (chạy được trong tiến trình con)
# ==============================================================================
def simulate_point(job):
    ebn0_db, profile = job["ebn0_db"], job["profile"]
    max_frames, min_frames = job["max_frames"], job["min_frames"]

    snr_db = float(C.ebn0_to_snr_db(ebn0_db))
    noise_var = float(C.snr_db_to_noise_var(snr_db))
    channel = build_channel_fn(profile)

    receivers = {"MMSE": lambda y, H: sfbc_mmse_decode(y, H, noise_var)}
    if job["use_zf"] and sfbc_zf_decode is not None:
        receivers["ZF"] = lambda y, H: sfbc_zf_decode(y, H)

    # Seed riêng cho từng (profile, Eb/N0): kết quả một điểm không phụ thuộc điểm khác, thứ tự chạy hay --jobs.
    ss = np.random.SeedSequence([C.RANDOM_SEED, zlib.crc32(profile.encode()), int(round(ebn0_db * 100))])
    ss_bits, ss_legacy = ss.spawn(2)
    rng = np.random.default_rng(ss_bits)
    np.random.seed(int(ss_legacy.generate_state(1)[0]))      # cho các module dùng np.random.* toàn cục

    n_ofdm, n_fft, n_cp = C.N_OFDM_PER_FRAME, C.N_FFT, C.N_CP
    acc = {name: {"be": 0, "se": 0, "be2": 0.0, "se2": 0.0} for name in receivers}
    t0, frames = time.time(), 0

    while frames < max_frames:
        frames += 1
        tx_bits = rng.integers(0, 2, size=C.BITS_PER_FRAME)
        tx_syms = np.asarray(qam16_mod(tx_bits)).reshape(n_ofdm, n_fft)      # Es = 1
        tx_grid = sfbc_encode(tx_syms)                                       # (2, n, k), tổng công suất = 1
        tx_time = ofdm_mod(tx_grid, n_cp)                                    # IFFT ortho + CP
        rx_time, H = channel(tx_time, snr_db)                                # Rayleigh + AWGN(N0)
        rx_grid = ofdm_demod(rx_time, n_fft=n_fft, n_cp=n_cp)                # bỏ CP + FFT ortho
        if frames == 1:
            _check_shapes(tx_grid, tx_time, rx_time, H, rx_grid)

        for name, decode in receivers.items():
            est = np.asarray(decode(rx_grid, H))
            if est.shape != (n_ofdm, n_fft):
                raise ValueError(f"[{name}] trả về shape {est.shape}, cần {(n_ofdm, n_fft)}")
            rx_bits = qam16_demod(est.reshape(-1))
            be, se = _block_errors(tx_bits, rx_bits, n_ofdm)
            a = acc[name]
            a["be"] += int(be.sum());              a["se"] += int(se.sum())
            a["be2"] += float(np.sum(be.astype(float) ** 2))
            a["se2"] += float(np.sum(se.astype(float) ** 2))

        done = all(a["be"] >= C.MIN_BIT_ERRORS and a["se"] >= C.MIN_SYM_ERRORS for a in acc.values())
        if frames >= min_frames and done:
            break

    n_blocks = frames * n_ofdm
    n_bits, n_syms = n_blocks * C.BITS_PER_OFDM_BLOCK, n_blocks * n_fft
    rows = {}
    for name, a in acc.items():
        assert a["se"] <= a["be"] <= C.K_BITS * a["se"], "Vi phạm SER/4 <= BER <= SER: lỗi đếm"
        rows[name] = {
            "profile": profile, "receiver": name, "ebn0_db": float(ebn0_db), "snr_db": snr_db,
            "noise_var": noise_var, "seed": C.RANDOM_SEED, "frames": frames, "blocks": n_blocks,
            "bits": n_bits, "syms": n_syms, "bit_errors": a["be"], "sym_errors": a["se"],
            "ber": a["be"] / n_bits, "ser": a["se"] / n_syms,
            "ber_se": _std_err(a["be"], a["be2"], n_blocks, C.BITS_PER_OFDM_BLOCK),
            "ser_se": _std_err(a["se"], a["se2"], n_blocks, n_fft),
            "ub95_zero": _zero_error_upper_bound(n_blocks) if a["be"] == 0 else float("nan"),
        }
    return {"ebn0_db": float(ebn0_db), "elapsed": time.time() - t0, "rows": rows}


# ==============================================================================
# 4. SWEEP
# ==============================================================================
def _print_point(res):
    for name, r in res["rows"].items():
        low = "  <-- ÍT LỖI" if r["bit_errors"] < C.MIN_BIT_ERRORS or r["sym_errors"] < C.MIN_SYM_ERRORS else ""
        print(f"Eb/N0 = {r['ebn0_db']:5.1f} dB | {name:<4} | khung = {r['frames']:3d} | "
              f"BER = {r['ber']:.3e} | SER = {r['ser']:.3e} | lỗi bit/ký hiệu = "
              f"{r['bit_errors']}/{r['sym_errors']} | {res['elapsed']:.1f}s{low}", flush=True)


def run_sweep(ebn0_list, profile, jobs, max_frames, min_frames, use_zf):
    task = [{"ebn0_db": float(e), "profile": profile, "max_frames": max_frames,
             "min_frames": min_frames, "use_zf": use_zf} for e in ebn0_list]
    results = []
    if jobs <= 1:
        for t in task:
            res = simulate_point(t)
            _print_point(res)
            results.append(res)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futures = [ex.submit(simulate_point, t) for t in task]
            for f in as_completed(futures):
                res = f.result()
                _print_point(res)
                results.append(res)
    results.sort(key=lambda r: r["ebn0_db"])
    by_rx = {}
    for res in results:
        for name, row in res["rows"].items():
            by_rx.setdefault(name, []).append(row)
    return by_rx


def ebn0_at_target(rows, key="ber", target=C.BER_TARGET):
    """Nội suy tuyến tính log10(BER) theo dB giữa 2 điểm liên tiếp kẹp ngưỡng; chỉ dùng điểm đủ lỗi."""
    thr_key = "bit_errors" if key == "ber" else "sym_errors"
    thr = C.MIN_BIT_ERRORS if key == "ber" else C.MIN_SYM_ERRORS
    for lo, hi in zip(rows[:-1], rows[1:]):
        if lo[key] >= target > hi[key] > 0 and lo[thr_key] >= thr and hi[thr_key] >= thr:
            x0, x1 = lo["ebn0_db"], hi["ebn0_db"]
            y0, y1 = np.log10(lo[key]), np.log10(hi[key])
            return float(x0 + (np.log10(target) - y0) * (x1 - x0) / (y1 - y0))
    return None


# ==============================================================================
# 5. LƯU KẾT QUẢ & VẼ ĐỒ THỊ
# ==============================================================================
CSV_FIELDS = ["profile", "receiver", "ebn0_db", "snr_db", "noise_var", "seed", "frames", "blocks",
              "bits", "syms", "bit_errors", "sym_errors", "ber", "ser", "ber_se", "ser_se",
              "ub95_zero", "ber_awgn_theory", "ser_awgn_theory"]


def save_results(by_rx, profile, outdir, argv):
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(outdir, f"ber_ser_{profile}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for rows in by_rx.values():
            for r in rows:
                th_ber, th_ser = theoretical_16qam_awgn(r["ebn0_db"])
                out = dict(r, ber_awgn_theory=float(th_ber), ser_awgn_theory=float(th_ser))
                fixed = {"ebn0_db": "{:.2f}", "snr_db": "{:.2f}"}          # còn lại: ký hiệu khoa học
                w.writerow({k: (fixed.get(k, "{:.6e}").format(v) if isinstance(v, float) else v)
                            for k, v in out.items()})
    cfg_path = os.path.join(outdir, f"config_used_{profile}.json")
    snapshot = C.as_dict(profile)
    snapshot.update({"command": " ".join(argv), "timestamp": datetime.now().isoformat(timespec="seconds"),
                     "python": platform.python_version(), "numpy": np.__version__,
                     "receivers": list(by_rx.keys())})
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Đã lưu bảng số liệu : {csv_path}")
    print(f"[INFO] Đã lưu cấu hình dùng: {cfg_path}")


def plot_results(by_rx, profile, outdir, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"MMSE": ("tab:blue", "o", "-"), "ZF": ("tab:orange", "s", "--")}
    panels = [("BER", "ber", "bit_errors", C.MIN_BIT_ERRORS), ("SER", "ser", "sym_errors", C.MIN_SYM_ERRORS)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    ebn0_grid = np.linspace(min(r["ebn0_db"] for rows in by_rx.values() for r in rows),
                            max(r["ebn0_db"] for rows in by_rx.values() for r in rows), 200)
    th_ber, th_ser = theoretical_16qam_awgn(ebn0_grid)

    for ax, (label, key, ekey, thr) in zip(axes, panels):
        positive = []
        for name, rows in by_rx.items():
            color, marker, ls = style.get(name, ("k", "^", "-"))
            x = np.array([r["ebn0_db"] for r in rows])
            y = np.array([r[key] for r in rows])
            err = np.array([r[ekey] for r in rows])
            ub = np.array([r["ub95_zero"] for r in rows])
            ok = err > 0
            ax.semilogy(x[ok], y[ok], ls=ls, color=color, lw=1.8, label=f"{label} {name} (SFBC, mô phỏng)")
            enough = ok & (err >= thr)
            ax.semilogy(x[enough], y[enough], ls="none", marker=marker, ms=7, color=color)
            few = ok & (err < thr)
            if few.any():
                ax.semilogy(x[few], y[few], ls="none", marker=marker, ms=7, mfc="white", color=color, mew=1.5)
            zero = ~ok
            if zero.any():
                ax.semilogy(x[zero], ub[zero], ls="none", marker="v", ms=8, mfc="white", color=color, mew=1.5)
            positive += list(y[ok]) + list(ub[zero])
        ax.semilogy(ebn0_grid, th_ber if key == "ber" else th_ser, "k--", lw=1.2, alpha=0.7,
                    label=f"{label} lý thuyết SISO 16-QAM, kênh AWGN (đối chiếu)")
        if key == "ber":
            ax.axhline(C.BER_TARGET, color="gray", ls=":", lw=1)
            hit = ebn0_at_target(by_rx["MMSE"], "ber") if "MMSE" in by_rx else None
            if hit is not None:
                ax.annotate(f"MMSE: BER = {C.BER_TARGET:g} tại ≈ {hit:.2f} dB", xy=(hit, C.BER_TARGET),
                            xytext=(hit + 1.5, C.BER_TARGET * 8), arrowprops={"arrowstyle": "->"}, fontsize=10)
        ax.plot([], [], ls="none", marker="o", mfc="white", mew=1.5, color="gray", label=f"marker rỗng: < {thr} lỗi (kém tin cậy)")
        ax.plot([], [], ls="none", marker="v", mfc="white", mew=1.5, color="gray", label="▽: 0 lỗi, cận trên 95% theo số khối")
        ax.set_ylim(10 ** np.floor(np.log10(min(positive) / 3.0)) if positive else 1e-6, 1)
        ax.set_xlabel(r"$E_b/N_0$ hữu ích (dB) — không tính năng lượng CP", fontsize=11)
        ax.set_ylabel(label, fontsize=12)
        ax.grid(True, which="both", ls=":", lw=0.7)
        ax.legend(loc="lower left", fontsize=8.5)
    prof = C.CHANNEL_PROFILES[profile]
    fig.suptitle(f"2x2 MIMO-OFDM, 16-QAM Gray, SFBC, CSI hoàn hảo — kênh '{profile}' "
                 f"(trễ {list(prof['delays'])}, N_FFT={C.N_FFT}, N_CP={C.N_CP})\n"
                 f"Eb/N0 hữu ích (không tính CP) | nhiễu N0 tính từ Es = 1 danh định",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(outdir, f"ber_ser_{profile}.png")
    fig.savefig(path, dpi=300)
    print(f"[INFO] Đã lưu đồ thị       : {path}")
    if show:
        plt.show()
    plt.close(fig)


# ==============================================================================
# 6. KIỂM THỬ TÍCH HỢP (chạy trước sweep; sai là dừng ngay, chỉ rõ module nào)
# ==============================================================================
def _pair_system(rx_grid, H):
    """Hệ y = G s + n cho từng cặp (a, b) = (2p, 2p+1); hàng: [Y1[a], Y2[a], Y1*[b], Y2*[b]] (kế hoạch 2.3)."""
    Ya, Yb = rx_grid[:, :, 0::2], rx_grid[:, :, 1::2]
    Ha, Hb = H[..., 0::2], H[..., 1::2]
    y = np.stack([Ya[0], Ya[1], np.conj(Yb[0]), np.conj(Yb[1])], axis=-1)
    G = np.empty(Ya.shape[1:] + (4, 2), dtype=complex)
    G[..., 0, 0], G[..., 0, 1] = Ha[0, 0], Ha[0, 1]
    G[..., 1, 0], G[..., 1, 1] = Ha[1, 0], Ha[1, 1]
    G[..., 2, 0], G[..., 2, 1] = np.conj(Hb[0, 1]), -np.conj(Hb[0, 0])
    G[..., 3, 0], G[..., 3, 1] = np.conj(Hb[1, 1]), -np.conj(Hb[1, 0])
    return y, G / np.sqrt(2.0)


def _unpair(z, shape):
    out = np.empty(shape, dtype=complex)
    out[:, 0::2], out[:, 1::2] = z[..., 0], z[..., 1]
    return out


def reference_mmse(rx_grid, H, noise_var):
    """Tham chiếu độc lập: W = (G^H G + N0 I)^-1 G^H, rồi chia g_i = [WG]_ii (Es = 1)."""
    y, G = _pair_system(rx_grid, H)
    Gh = np.conj(np.swapaxes(G, -1, -2))
    A = Gh @ G + noise_var * np.eye(2)
    s_tilde = np.linalg.solve(A, Gh @ y[..., None])[..., 0]
    WG = np.linalg.solve(A, Gh @ G)
    g = np.stack([WG[..., 0, 0], WG[..., 1, 1]], axis=-1)
    return _unpair(s_tilde / g, rx_grid.shape[1:])


def reference_zf(rx_grid, H):
    y, G = _pair_system(rx_grid, H)
    Gh = np.conj(np.swapaxes(G, -1, -2))
    return _unpair(np.linalg.solve(Gh @ G, Gh @ y[..., None])[..., 0], rx_grid.shape[1:])


class _Report:
    def __init__(self):
        self.failed = 0

    def check(self, name, ok, detail=""):
        ok = bool(ok)
        self.failed += (not ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    def guard(self, title, fn, *args):
        print(f"[TEST] {title}")
        try:
            fn(self, *args)
        except Exception as exc:                     # lỗi chạy/shape cũng là FAIL có giải thích
            self.failed += 1
            print(f"  [FAIL] ngoại lệ {type(exc).__name__}: {exc}")


def _random_grid(rng, n_blocks=C.N_OFDM_PER_FRAME):
    bits = rng.integers(0, 2, size=n_blocks * C.BITS_PER_OFDM_BLOCK)
    return bits, np.asarray(qam16_mod(bits)).reshape(n_blocks, C.N_FFT)


def _t_modem(R, rng):
    idx = np.arange(16)
    bits = ((idx[:, None] >> np.arange(3, -1, -1)) & 1).reshape(-1)
    s = np.asarray(qam16_mod(bits)).reshape(-1)
    lvl = {(0, 0): -3, (0, 1): -1, (1, 1): 1, (1, 0): 3}                    # kế hoạch 2.2: 00,01,11,10
    b = bits.reshape(16, 4)
    expect = np.array([lvl[(r[0], r[1])] + 1j * lvl[(r[2], r[3])] for r in b]) / np.sqrt(10.0)
    R.check("16-QAM: đủ 16 điểm phân biệt", len(np.unique(np.round(s, 9))) == 16)
    R.check("16-QAM: Es = 1", abs(np.mean(np.abs(s) ** 2) - 1.0) < 1e-9, f"Es = {np.mean(np.abs(s) ** 2):.6f}")
    R.check("16-QAM: đúng quy ước Gray của kế hoạch (2 bit đầu = I, 2 bit sau = Q; 00,01,11,10 <-> -3,-1,1,3)",
            np.allclose(s, expect))
    R.check("16-QAM: demod(mod(bit)) == bit", np.array_equal(np.asarray(qam16_demod(s)).reshape(-1), bits))


def _t_sfbc_ofdm(R, rng):
    _, s = _random_grid(rng)
    X = np.asarray(sfbc_encode(s))
    R.check("SFBC: shape (2, n, k)", X.shape == (2,) + s.shape, str(X.shape))
    p = np.mean(np.sum(np.abs(X) ** 2, axis=0))
    R.check("SFBC: tổng công suất 2 anten = 1 / sóng mang", abs(p - 1.0) < 0.05, f"{p:.4f}")
    s1, s2 = s[:, 0], s[:, 1]
    alamouti = (np.allclose(X[0, :, 0], s1 / np.sqrt(2)) and np.allclose(X[0, :, 1], -np.conj(s2) / np.sqrt(2))
                and np.allclose(X[1, :, 0], s2 / np.sqrt(2)) and np.allclose(X[1, :, 1], np.conj(s1) / np.sqrt(2)))
    R.check("SFBC: đúng ma trận [s1, -s2*; s2, s1*]/sqrt(2) (hàng = anten, cột = sóng mang 2p, 2p+1)", alamouti)

    x = np.asarray(ofdm_mod(X, C.N_CP))
    blk = C.N_FFT + C.N_CP
    R.check("OFDM: shape (2, n*(N_FFT+N_CP))", x.shape == (2, s.shape[0] * blk), str(x.shape))
    pt = np.mean(np.sum(np.abs(x) ** 2, axis=0))
    R.check("OFDM: công suất thời gian tổng 2 anten = 1 / mẫu (IFFT 'ortho')", abs(pt - 1.0) < 0.05, f"{pt:.4f}")
    xb = x.reshape(2, -1, blk)
    R.check("OFDM: CP = N_CP mẫu cuối của phần hữu ích", np.allclose(xb[..., :C.N_CP], xb[..., -C.N_CP:]))
    Y = np.asarray(ofdm_demod(x, n_fft=C.N_FFT, n_cp=C.N_CP))
    R.check("OFDM: ofdm_demod(ofdm_mod(X)) == X", np.allclose(Y, X, atol=1e-9),
            f"sai số tối đa {np.max(np.abs(Y - X)):.2e}")


def _t_channel(R, rng, profile):
    ch = build_channel_fn(profile)
    zeros = np.zeros((2, C.N_OFDM_PER_FRAME * (C.N_FFT + C.N_CP)), dtype=complex)
    snr = float(C.ebn0_to_snr_db(10.0))
    n0 = float(C.snr_db_to_noise_var(snr))
    y, _ = ch(zeros, snr)
    ratio = np.mean(np.abs(y) ** 2, axis=-1) / n0
    R.check("Kênh: phương sai nhiễu mỗi anten thu = N0 danh định (không phụ thuộc fading)",
            np.all(np.abs(ratio - 1.0) < 0.08), f"đo/N0 = {np.round(ratio, 3).tolist()}")
    Hs = np.concatenate([np.asarray(ch(zeros, snr)[1]) for _ in range(20)], axis=2)
    per_link = np.mean(np.abs(Hs) ** 2, axis=(2, 3))
    R.check("Kênh: E|H_ij|^2 = 1 trên cả 4 liên kết", np.all(np.abs(per_link - 1.0) < 0.12),
            f"{np.round(per_link, 3).tolist()}")
    R.check("Kênh: mỗi khối OFDM có hiện thực kênh độc lập", not np.allclose(Hs[..., 0, :], Hs[..., 1, :]))

    _, s = _random_grid(rng)
    X = np.asarray(sfbc_encode(s))
    x = np.asarray(ofdm_mod(X, C.N_CP))
    y, H = ch(x, 300.0)                                          # nhiễu ~ 1e-15: coi như không nhiễu
    Y = np.asarray(ofdm_demod(y, n_fft=C.N_FFT, n_cp=C.N_CP))
    err = np.max(np.abs(Y - np.einsum("ijnk,jnk->ink", H, X)))
    R.check("Kênh: tích chập miền thời gian + bỏ CP + FFT == H·X miền tần số", err < 1e-6, f"sai số tối đa {err:.2e}")


def _t_receiver(R, rng, profile):
    ch = build_channel_fn(profile)
    errs_b = errs_s = 0
    for _ in range(2):                                           # (a) không nhiễu, kênh đủ hạng -> 0 lỗi
        bits, s = _random_grid(rng)
        x = np.asarray(ofdm_mod(sfbc_encode(s), C.N_CP))
        y, H = ch(x, 300.0)
        Y = np.asarray(ofdm_demod(y, n_fft=C.N_FFT, n_cp=C.N_CP))
        rb = qam16_demod(np.asarray(sfbc_mmse_decode(Y, H, 1e-12)).reshape(-1))
        be, se = _block_errors(bits, rb, s.shape[0])
        errs_b += be.sum(); errs_s += se.sum()
    R.check("Toàn chuỗi không nhiễu (MMSE): BER = SER = 0", errs_b == 0 and errs_s == 0,
            f"lỗi bit/ký hiệu = {errs_b}/{errs_s}")

    snr = float(C.ebn0_to_snr_db(10.0))
    n0 = float(C.snr_db_to_noise_var(snr))
    _, s = _random_grid(rng)
    x = np.asarray(ofdm_mod(sfbc_encode(s), C.N_CP))
    y, H = ch(x, snr)
    Y = np.asarray(ofdm_demod(y, n_fft=C.N_FFT, n_cp=C.N_CP))
    est = np.asarray(sfbc_mmse_decode(Y, H, n0))
    ok = np.allclose(est, reference_mmse(Y, H, n0), rtol=1e-6, atol=1e-8)
    R.check("MMSE khớp tham chiếu độc lập tại 10 dB (hiệu chỉnh g_i, dấu/liên hợp hàng 3–4 của G, thứ tự cặp 2p,2p+1)",
            ok, "" if ok else f"lệch tối đa {np.max(np.abs(est - reference_mmse(Y, H, n0))):.3e}")
    if sfbc_zf_decode is not None:
        zf = np.asarray(sfbc_zf_decode(Y, H))
        R.check("ZF khớp tham chiếu độc lập", np.allclose(zf, reference_zf(Y, H), rtol=1e-6, atol=1e-8))
    else:
        print("  [SKIP] ZF: equalizer.sfbc_zf_decode chưa có — bỏ qua so sánh MMSE/ZF")


def _t_awgn_benchmark(R, rng):
    """SISO-OFDM 16-QAM trên AWGN với chuẩn hoá của kế hoạch -> phải trùng công thức chính xác (kiểm Es, N0, ortho)."""
    n_blocks = 1500
    for eb in (0.0, 5.0, 10.0):
        n0 = float(C.ebn0_to_noise_var(eb))
        bits = rng.integers(0, 2, size=n_blocks * C.BITS_PER_OFDM_BLOCK)
        s = np.asarray(qam16_mod(bits)).reshape(n_blocks, C.N_FFT)
        x = np.fft.ifft(s, axis=-1, norm="ortho")
        noise = np.sqrt(n0 / 2) * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
        z = np.fft.fft(x + noise, axis=-1, norm="ortho")
        be, se = _block_errors(bits, qam16_demod(z.reshape(-1)), n_blocks)
        ber, ser = be.sum() / bits.size, se.sum() / (n_blocks * C.N_FFT)
        tb, ts = theoretical_16qam_awgn(eb)
        tol_s = 4 * np.sqrt(ts * (1 - ts) / (n_blocks * C.N_FFT))
        tol_b = 5 * 1.3 * np.sqrt(tb * (1 - tb) / bits.size)
        R.check(f"SISO-AWGN {eb:4.1f} dB: SER, BER khớp lý thuyết chính xác",
                abs(ser - ts) < tol_s and abs(ber - tb) < tol_b,
                f"SER {ser:.4e} vs {float(ts):.4e} | BER {ber:.4e} vs {float(tb):.4e}")


def run_selftest(profile, seed=C.RANDOM_SEED):
    print("=" * 78)
    print(f"KIỂM THỬ TÍCH HỢP — profile '{profile}'")
    print("=" * 78)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    R = _Report()
    R.guard("Modem 16-QAM (thành viên 2/4)", _t_modem, rng)
    R.guard("SFBC + OFDM (thành viên 2)", _t_sfbc_ofdm, rng)
    R.guard("Kênh Rayleigh + AWGN (thành viên 3)", _t_channel, rng, profile)
    R.guard("Bộ thu SFBC-MMSE/ZF (thành viên 4)", _t_receiver, rng, profile)
    R.guard("Chuẩn hoá Eb/N0 & lý thuyết AWGN (thành viên 1/5)", _t_awgn_benchmark, rng)
    print("-" * 78)
    print("KẾT QUẢ: " + ("TẤT CẢ ĐẠT" if R.failed == 0 else f"{R.failed} KIỂM TRA KHÔNG ĐẠT"))
    return R.failed == 0


# ==============================================================================
# 7. ĐIỂM VÀO
# ==============================================================================
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Mô phỏng 2x2 MIMO-OFDM | 16-QAM | SFBC | MMSE (Đề 8)")
    p.add_argument("--profile", default=C.DEFAULT_PROFILE, choices=list(C.CHANNEL_PROFILES))
    p.add_argument("--selftest", action="store_true", help="chỉ chạy kiểm thử tích hợp rồi thoát")
    p.add_argument("--skip-selftest", action="store_true", help="bỏ qua kiểm thử trước khi sweep")
    p.add_argument("--quick", action="store_true", help="chạy thử nhanh: 3 điểm Eb/N0, tối đa 20 khung")
    p.add_argument("--jobs", type=int, default=1, help="số tiến trình song song theo điểm Eb/N0")
    p.add_argument("--max-frames", type=int, default=None, help="ghi đè MAX_FRAMES")
    p.add_argument("--no-zf", action="store_true", help="không chạy bộ thu ZF")
    p.add_argument("--outdir", default=C.OUTPUT_DIR)
    p.add_argument("--no-show", action="store_true", help="không mở cửa sổ đồ thị (chạy trên server)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    C.validate_config(args.profile)

    if args.selftest:
        sys.exit(0 if run_selftest(args.profile) else 1)
    if not args.skip_selftest and not run_selftest(args.profile):
        print("[DỪNG] Kiểm thử tích hợp không đạt — sửa module bị báo FAIL trước khi chạy sweep "
              "(hoặc dùng --skip-selftest nếu chắc chắn).")
        sys.exit(1)

    if args.quick:
        ebn0_list, max_frames, min_frames = [0.0, 10.0, 20.0], 20, 2
    else:
        ebn0_list = [float(e) for e in C.EBN0_DB_RANGE]
        max_frames, min_frames = C.MAX_FRAMES, C.MIN_FRAMES
    if args.max_frames:
        max_frames = args.max_frames
        min_frames = min(min_frames, max_frames)

    use_zf = (not args.no_zf) and sfbc_zf_decode is not None
    print("=" * 78)
    print(f"MÔ PHỎNG {C.N_TX}x{C.N_RX} MIMO-OFDM | {C.M}-QAM Gray | SFBC | MMSE" + (" + ZF" if use_zf else ""))
    print(f"N_FFT={C.N_FFT}, N_CP={C.N_CP}, kênh '{args.profile}' "
          f"(trễ {list(C.CHANNEL_PROFILES[args.profile]['delays'])}), seed={C.RANDOM_SEED}, jobs={args.jobs}")
    print(f"{len(ebn0_list)} điểm Eb/N0, khung = {C.N_OFDM_PER_FRAME} khối OFDM; dừng khi >= "
          f"{C.MIN_BIT_ERRORS} lỗi bit và {C.MIN_SYM_ERRORS} lỗi ký hiệu (sàn {min_frames}, trần {max_frames} khung)")
    print("=" * 78)

    t0 = time.time()
    by_rx = run_sweep(ebn0_list, args.profile, args.jobs, max_frames, min_frames, use_zf)
    print("=" * 78)
    print(f"HOÀN THÀNH TRONG {time.time() - t0:.1f} GIÂY.")
    for name, rows in by_rx.items():
        hit = ebn0_at_target(rows, "ber")
        print(f"  [{name}] Eb/N0 tại BER = {C.BER_TARGET:g}: " +
              (f"{hit:.2f} dB (nội suy log giữa 2 điểm đủ lỗi)" if hit is not None
               else "chưa kẹp được ngưỡng bằng 2 điểm đủ lỗi — thêm điểm Eb/N0 hoặc tăng MAX_FRAMES"))

    save_results(by_rx, args.profile, args.outdir, sys.argv)
    plot_results(by_rx, args.profile, args.outdir, show=not args.no_show)


if __name__ == "__main__":
    main()
