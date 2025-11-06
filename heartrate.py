from scipy import signal

# Calculate heart rate from FFT peaks
def find_heart_rate(fft, freqs, freq_min, freq_max):
    import numpy as np

    # Build amplitude array for frequency bins within range
    fft_maximums = np.zeros(fft.shape[0], dtype=np.float32)
    for i in range(fft.shape[0]):
        if freq_min <= freqs[i] <= freq_max:
            fft_map = np.abs(fft[i])
            # maximum amplitude across spatial channels
            fft_maximums[i] = float(fft_map.max())

    # Find peaks in the amplitude spectrum
    peaks, properties = signal.find_peaks(fft_maximums)

    if len(peaks) == 0:
        # No clear peak found
        return None

    # Select peak with maximum amplitude
    peak_amplitudes = fft_maximums[peaks]
    best_idx = peaks[np.argmax(peak_amplitudes)]

    # Convert frequency (Hz) to beats per minute
    return float(freqs[best_idx]) * 60.0
