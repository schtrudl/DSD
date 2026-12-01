"""Plot idealized quantization-noise spectra for DSM and LPCM."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PCM_SAMPLE_RATE = 44_100
OVERSAMPLED_PCM_SAMPLE_RATE = 88_200
DSD64_SAMPLE_RATE = 64 * PCM_SAMPLE_RATE
PCM_BITS = 16
FULL_SCALE_SINE_POWER = 0.5
DISPLAY_FLOOR_DBFS_PER_HZ = -360


def quantization_noise_spectrum_dbfs_per_hz(
    frequency_hz: np.ndarray,
    sample_rate: int,
    quantization_noise_variance: float,
    order: int,
) -> np.ndarray:
    """Return one-sided output noise PSD for white quantizer error and NTF."""
    if order < 0:
        raise ValueError("Order must be non-negative")
    if np.any((frequency_hz < 0) | (frequency_hz > sample_rate / 2)):
        raise ValueError("Frequency must be between 0 and Nyquist")

    normalized_frequency = frequency_hz / sample_rate
    ntf_power = (2 * np.sin(np.pi * normalized_frequency)) ** (2 * order)
    one_sided_psd = 2 * quantization_noise_variance / sample_rate * ntf_power
    relative_psd = one_sided_psd / FULL_SCALE_SINE_POWER
    floor = 10 ** (DISPLAY_FLOOR_DBFS_PER_HZ / 10)
    return 10 * np.log10(np.maximum(relative_psd, floor))


def plot_quantization_noise_spectra() -> None:
    """Plot DSD64 DSM noise spectra and the CD LPCM noise floor in hertz."""
    frequency_hz = np.geomspace(10, DSD64_SAMPLE_RATE / 2, 3000)
    pcm_frequency_hz = np.geomspace(10, PCM_SAMPLE_RATE / 2, 1000)
    oversampled_pcm_frequency_hz = np.geomspace(
        10, OVERSAMPLED_PCM_SAMPLE_RATE / 2, 1000
    )
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.axvspan(20, 20_000, color="yellow", alpha=0.18, zorder=0)

    pcm_step = 2 / 2**PCM_BITS
    pcm_noise_variance = pcm_step**2 / 12
    pcm_noise_dbfs_per_hz = quantization_noise_spectrum_dbfs_per_hz(
        pcm_frequency_hz,
        PCM_SAMPLE_RATE,
        pcm_noise_variance,
        order=0,
    )
    axis.plot(
        pcm_frequency_hz,
        pcm_noise_dbfs_per_hz,
        label="PCM (16-bit, 44.1 kHz)",
    )
    oversampled_pcm_noise_dbfs_per_hz = quantization_noise_spectrum_dbfs_per_hz(
        oversampled_pcm_frequency_hz,
        OVERSAMPLED_PCM_SAMPLE_RATE,
        pcm_noise_variance,
        order=0,
    )
    axis.plot(
        oversampled_pcm_frequency_hz,
        oversampled_pcm_noise_dbfs_per_hz,
        label="Oversampled PCM (16-bit, 88.2 kHz)",
    )

    for order in range(1, 4):
        ordinal = "st" if order == 1 else "nd" if order == 2 else "rd"
        label = f"{order}{ordinal}-order ΔΣ (2.8224 MHz)"
        noise_dbfs_per_hz = quantization_noise_spectrum_dbfs_per_hz(
            frequency_hz,
            DSD64_SAMPLE_RATE,
            quantization_noise_variance=1 / 3,
            order=order,
        )
        axis.plot(frequency_hz, noise_dbfs_per_hz, label=label)

    axis.set(
        title="",
        xlabel="Frequency (Hz)",
        ylabel="Noise power spectral density (dBFS/Hz)",
        xlim=(frequency_hz[0], frequency_hz[-1]),
    )
    ticks_hz = [
        10,
        100,
        1_000,
        10_000,
        44_100,
        100_000,
        1_000_000,
        DSD64_SAMPLE_RATE / 2,
    ]
    axis.set_xticks(
        ticks_hz,
        ["10", "100", "1k", "10k", "44.1k", "100k", "1M", "1.4112M"],
    )
    axis.set_xscale("log")
    axis.grid(True, which="both", linestyle=":", alpha=0.7)
    axis.legend()
    figure.tight_layout()
    figure.savefig(
        Path(__file__).with_name("quantization_noise_spectra.pdf"),
        format="pdf",
        bbox_inches="tight",
    )
    plt.show()


if __name__ == "__main__":
    plot_quantization_noise_spectra()
