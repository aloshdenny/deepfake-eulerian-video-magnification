"""
Deepfake Detection using Eulerian Video Magnification
Based on the principle that deepfakes lose physiological signals like heartbeat-induced color changes
"""

import numpy as np
import cv2
from scipy import stats
from scipy.signal import find_peaks


class DeepfakeDetector:
    def __init__(self, freq_min=1.0, freq_max=1.8, confidence_threshold=0.6):
        """
        Initialize deepfake detector
        
        Args:
            freq_min: Minimum heart rate frequency in Hz (default 60 bpm)
            freq_max: Maximum heart rate frequency in Hz (default 108 bpm)
            confidence_threshold: Threshold for real/fake classification (0-1)
        """
        self.freq_min = freq_min
        self.freq_max = freq_max
        self.confidence_threshold = confidence_threshold
        
    def analyze_pulse_signal(self, fft, frequencies, freq_min, freq_max):
        """
        Analyze the quality and consistency of pulse signal
        Returns multiple features that indicate real vs fake video
        """
        # Convert FFT to 1D array and take absolute value (magnitude)
        fft_flat = np.abs(fft).flatten()
        
        # Ensure frequencies is also 1D
        if frequencies.ndim > 1:
            frequencies = frequencies.flatten()
        
        # Make sure they have the same length
        if len(fft_flat) != len(frequencies):
            # If they don't match, create frequencies array
            frequencies = np.fft.fftfreq(len(fft_flat), d=1.0)[:len(fft_flat)//2]
            fft_flat = fft_flat[:len(frequencies)]
        
        # Get the frequency range of interest (heart rate range)
        freq_mask = (frequencies >= freq_min) & (frequencies <= freq_max)
        fft_hr_range = fft_flat[freq_mask]
        frequencies_hr = frequencies[freq_mask]
        
        if len(fft_hr_range) == 0:
            return {
                'peak_strength': 0,
                'snr': 0,
                'peak_sharpness': 0,
                'harmonic_consistency': 0,
                'is_real': False,
                'confidence': 0,
                'fundamental_frequency': 0
            }
        
        # Feature 1: Peak Strength
        # Real videos have strong, clear peaks in the heart rate frequency range
        peak_power = np.max(fft_hr_range)
        mean_power = np.mean(fft_flat)
        peak_strength = peak_power / (mean_power + 1e-10)
        
        # Feature 2: Signal-to-Noise Ratio (SNR)
        # Calculate noise as power outside the heart rate range
        noise_mask = (frequencies < freq_min) | (frequencies > freq_max)
        noise_power = np.mean(fft_flat[noise_mask])
        signal_power = np.mean(fft_hr_range)
        snr = signal_power / (noise_power + 1e-10)
        
        # Feature 3: Peak Sharpness
        # Real pulses have sharp, well-defined peaks; deepfakes have diffuse energy
        peaks, properties = find_peaks(fft_hr_range, height=0)
        if len(peaks) > 0:
            # Width of the peak (narrower is better)
            peak_idx = np.argmax(fft_hr_range)
            # Calculate full width at half maximum (FWHM)
            half_max = fft_hr_range[peak_idx] / 2
            left_idx = peak_idx
            right_idx = peak_idx
            
            while left_idx > 0 and fft_hr_range[left_idx] > half_max:
                left_idx -= 1
            while right_idx < len(fft_hr_range) - 1 and fft_hr_range[right_idx] > half_max:
                right_idx += 1
            
            peak_width = right_idx - left_idx
            # Narrower peak = higher score (invert width)
            peak_sharpness = 1.0 / (peak_width + 1)
        else:
            peak_sharpness = 0
        
        # Feature 4: Harmonic Consistency
        # Real heartbeats often have harmonics (2x, 3x the fundamental frequency)
        fundamental_freq = 0
        if len(peaks) > 0:
            peak_idx = np.argmax(fft_hr_range)
            fundamental_freq = frequencies_hr[peak_idx]
        else:
            fundamental_freq = 0
        
        # Look for second harmonic (2x fundamental)
        if fundamental_freq > 0:
            harmonic_freq = fundamental_freq * 2
            harmonic_mask = (frequencies >= harmonic_freq - 0.2) & (frequencies <= harmonic_freq + 0.2)
            if np.any(harmonic_mask):
                harmonic_power = np.max(fft_flat[harmonic_mask])
                harmonic_consistency = harmonic_power / (peak_power + 1e-10)
            else:
                harmonic_consistency = 0
        else:
            harmonic_consistency = 0
        
        # Combine features into a confidence score
        # Normalize features to 0-1 range
        peak_strength_norm = min(peak_strength / 10.0, 1.0)  # Expect values 0-10
        snr_norm = min(snr / 5.0, 1.0)  # Expect values 0-5
        peak_sharpness_norm = min(peak_sharpness * 5, 1.0)  # Scale up
        harmonic_norm = min(harmonic_consistency * 2, 1.0)  # Scale up
        
        # Weighted combination
        confidence = (
            0.35 * peak_strength_norm +
            0.30 * snr_norm +
            0.25 * peak_sharpness_norm +
            0.10 * harmonic_norm
        )
        
        is_real = confidence >= self.confidence_threshold
        
        return {
            'peak_strength': peak_strength,
            'snr': snr,
            'peak_sharpness': peak_sharpness,
            'harmonic_consistency': harmonic_consistency,
            'confidence': confidence,
            'is_real': is_real,
            'fundamental_frequency': fundamental_freq
        }
    
    def analyze_spatial_consistency(self, video_frames, num_regions=9):
        """
        Analyze if pulse signal is consistent across different face regions
        Deepfakes often have inconsistent signals across the face
        """
        if len(video_frames) == 0:
            return 0
        
        height, width = video_frames[0].shape[:2]
        region_h = height // 3
        region_w = width // 3
        
        region_signals = []
        
        # Divide face into grid regions
        for i in range(3):
            for j in range(3):
                y1, y2 = i * region_h, (i + 1) * region_h
                x1, x2 = j * region_w, (j + 1) * region_w
                
                # Extract mean color over time for this region
                region_signal = []
                for frame in video_frames:
                    region = frame[y1:y2, x1:x2]
                    mean_color = np.mean(region, axis=(0, 1))
                    region_signals.append(mean_color)
        
        # Calculate correlation between region signals
        # Real videos: high correlation; Deepfakes: low correlation
        region_signals = np.array(region_signals).reshape(num_regions, -1, 3)
        
        correlations = []
        for i in range(num_regions):
            for j in range(i + 1, num_regions):
                # Correlate green channel (most sensitive to pulse)
                corr = np.corrcoef(region_signals[i, :, 1], region_signals[j, :, 1])[0, 1]
                if not np.isnan(corr):
                    correlations.append(corr)
        
        spatial_consistency = np.mean(correlations) if correlations else 0
        return max(0, spatial_consistency)  # Clamp to non-negative
    
    def analyze_temporal_consistency(self, fft_over_time):
        """
        Analyze if the heart rate is stable over time
        Real videos: stable heart rate; Deepfakes: erratic or missing signal
        """
        if len(fft_over_time) < 2:
            return 0
        
        # Track dominant frequency over time windows
        dominant_frequencies = []
        for fft_window in fft_over_time:
            peak_idx = np.argmax(fft_window)
            dominant_frequencies.append(peak_idx)
        
        # Calculate variance of dominant frequency
        # Low variance = consistent = real
        frequency_variance = np.var(dominant_frequencies)
        
        # Convert variance to consistency score (inverse relationship)
        temporal_consistency = 1.0 / (1.0 + frequency_variance)
        
        return temporal_consistency
    
    def detect(self, fft, frequencies, freq_min=None, freq_max=None, 
               video_frames=None, detailed=False):
        """
        Main detection function
        
        Args:
            fft: FFT of the video signal
            frequencies: Corresponding frequencies
            freq_min: Override minimum frequency
            freq_max: Override maximum frequency
            video_frames: Original video frames for spatial analysis (optional)
            detailed: Return detailed analysis
            
        Returns:
            Dictionary with detection results
        """
        freq_min = freq_min or self.freq_min
        freq_max = freq_max or self.freq_max
        
        # Analyze pulse signal quality
        pulse_analysis = self.analyze_pulse_signal(fft, frequencies, freq_min, freq_max)
        
        result = {
            'is_real': pulse_analysis['is_real'],
            'confidence': pulse_analysis['confidence'],
            'verdict': 'REAL' if pulse_analysis['is_real'] else 'DEEPFAKE'
        }
        
        if detailed:
            result['pulse_features'] = pulse_analysis
            
            # Optional: spatial consistency check
            if video_frames is not None:
                spatial_score = self.analyze_spatial_consistency(video_frames)
                result['spatial_consistency'] = spatial_score
                
                # Update confidence with spatial information
                result['confidence'] = (
                    0.7 * pulse_analysis['confidence'] +
                    0.3 * spatial_score
                )
                result['is_real'] = result['confidence'] >= self.confidence_threshold
                result['verdict'] = 'REAL' if result['is_real'] else 'DEEPFAKE'
        
        return result
    
    def visualize_detection(self, fft, frequencies, detection_result, save_path=None):
        """
        Create visualization of the detection analysis
        """
        import matplotlib.pyplot as plt
        
        # Convert FFT to magnitude spectrum
        fft_magnitude = np.abs(fft).flatten()
        if frequencies.ndim > 1:
            frequencies = frequencies.flatten()
        
        # Make sure they match
        min_len = min(len(fft_magnitude), len(frequencies))
        fft_magnitude = fft_magnitude[:min_len]
        frequencies = frequencies[:min_len]
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot 1: FFT with heart rate range highlighted
        axes[0].plot(frequencies, fft_magnitude, 'b-', linewidth=1)
        axes[0].axvspan(self.freq_min, self.freq_max, alpha=0.3, color='green', 
                       label='Heart Rate Range')
        axes[0].set_xlabel('Frequency (Hz)')
        axes[0].set_ylabel('Magnitude')
        axes[0].set_title('Frequency Spectrum Analysis')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Detection features
        if 'pulse_features' in detection_result:
            features = detection_result['pulse_features']
            feature_names = ['Peak\nStrength', 'SNR', 'Peak\nSharpness', 
                           'Harmonic\nConsistency']
            feature_values = [
                min(features['peak_strength'] / 10, 1),
                min(features['snr'] / 5, 1),
                min(features['peak_sharpness'] * 5, 1),
                min(features['harmonic_consistency'] * 2, 1)
            ]
            
            colors = ['green' if v > 0.5 else 'red' for v in feature_values]
            axes[1].bar(feature_names, feature_values, color=colors, alpha=0.7)
            axes[1].axhline(y=self.confidence_threshold, color='orange', 
                          linestyle='--', label=f'Threshold ({self.confidence_threshold})')
            axes[1].set_ylabel('Normalized Score')
            axes[1].set_title('Detection Features')
            axes[1].set_ylim([0, 1])
            axes[1].legend()
            axes[1].grid(True, alpha=0.3, axis='y')
        
        # Add verdict text
        verdict_color = 'green' if detection_result['is_real'] else 'red'
        fig.suptitle(f"Verdict: {detection_result['verdict']} "
                    f"(Confidence: {detection_result['confidence']:.2%})",
                    fontsize=16, fontweight='bold', color=verdict_color)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        else:
            plt.show()
        
        return fig


def print_detection_report(detection_result):
    """
    Print a formatted report of the detection results
    """
    print("\n" + "="*60)
    print("DEEPFAKE DETECTION REPORT")
    print("="*60)
    
    verdict_symbol = "✓" if detection_result['is_real'] else "✗"
    print(f"\n{verdict_symbol} VERDICT: {detection_result['verdict']}")
    print(f"  Confidence: {detection_result['confidence']:.2%}")
    
    if 'pulse_features' in detection_result:
        print("\nPULSE SIGNAL ANALYSIS:")
        features = detection_result['pulse_features']
        print(f"  Peak Strength:        {features['peak_strength']:.3f}")
        print(f"  Signal-to-Noise:      {features['snr']:.3f}")
        print(f"  Peak Sharpness:       {features['peak_sharpness']:.3f}")
        print(f"  Harmonic Consistency: {features['harmonic_consistency']:.3f}")
        
        if features['fundamental_frequency'] > 0:
            bpm = features['fundamental_frequency'] * 60
            print(f"  Detected Heart Rate:  {bpm:.1f} BPM")
    
    if 'spatial_consistency' in detection_result:
        print(f"\nSPATIAL CONSISTENCY:    {detection_result['spatial_consistency']:.3f}")
    
    print("\n" + "="*60 + "\n")
