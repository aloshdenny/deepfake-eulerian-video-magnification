import numpy as np
import scipy.fftpack as fftpack


# Temporal bandpass filter with Fast-Fourier Transform (memory optimized)
def fft_filter(video, freq_min, freq_max, fps):
    # Convert to float32 if needed to save memory
    if video.dtype != np.float32:
        video = video.astype(np.float32)
    
    fft = fftpack.fft(video, axis=0)
    frequencies = fftpack.fftfreq(video.shape[0], d=1.0 / fps)
    bound_low = (np.abs(frequencies - freq_min)).argmin()
    bound_high = (np.abs(frequencies - freq_max)).argmin()
    fft[:bound_low] = 0
    fft[bound_high:-bound_high] = 0
    fft[-bound_low:] = 0
    iff = fftpack.ifft(fft, axis=0)
    result = np.abs(iff).astype(np.float32)
    result *= 100  # Amplification factor

    return result, fft, frequencies