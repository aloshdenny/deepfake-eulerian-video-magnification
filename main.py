import cv2
import pyramids
import heartrate
import preprocessing
import eulerian
import deepfake_detector
import numpy as np
import gc

# Frequency range for Fast-Fourier Transform
freq_min = 1
freq_max = 1.8

# Mode: 'heartrate' or 'deepfake'
MODE = 'heartrate'  # Change to 'heartrate' for original functionality

video_path = '/home/rishi/devmt/deepfake-eulerian-video-magnification/20251106_152546.mp4'

# Preprocessing phase - optimized to reduce memory
print("Reading + preprocessing video...")
video_frames, frame_ct, fps = preprocessing.read_video(video_path)

# Convert to float32 to save memory (instead of float64)
video_frames = [frame.astype(np.float32) for frame in video_frames]

# Build Laplacian video pyramid
print("Building Laplacian video pyramid...")
lap_video = pyramids.build_video_pyramid(video_frames)

# Free original video frames after pyramid is built
del video_frames
gc.collect()  # Force garbage collection

# Initialize detector if in deepfake mode
if MODE == 'deepfake':
    detector = deepfake_detector.DeepfakeDetector(
        freq_min=freq_min, 
        freq_max=freq_max,
        confidence_threshold=0.6
    )
    print("Deepfake detector initialized")

amplified_video_pyramid = []
heart_rate = None
detection_result = None
all_fft = []
all_frequencies = []

for i, video in enumerate(lap_video):
    if i == 0 or i == len(lap_video)-1:
        continue

    # Eulerian magnification with temporal FFT filtering
    print(f"Running FFT and Eulerian magnification on level {i}...")
    result, fft, frequencies = eulerian.fft_filter(video, freq_min, freq_max, fps)
    lap_video[i] += result
    
    # Compute heart rate from middle pyramid level when in heartrate mode
    if MODE == 'heartrate' and i == 1:
        try:
            heart_rate = heartrate.find_heart_rate(fft, frequencies, freq_min, freq_max)
            if heart_rate is None:
                print(f"Warning: could not estimate heart rate from level {i}")
            else:
                print(f"Estimated heart rate (from level {i}): {heart_rate:.2f} bpm")
        except Exception as e:
            print("Warning: failed to compute heart rate:", e)

    # Store FFT data for deepfake detection (only for middle level to save memory)
    if i == 1 and MODE == 'deepfake':
        all_fft.append(fft)
        all_frequencies.append(frequencies)

    # Free intermediate results
    del result, fft, frequencies
    gc.collect()

# Use stored FFT for detection
if MODE == 'deepfake' and len(all_fft) > 0:
    print("Analyzing for deepfake detection...")
    detector = deepfake_detector.DeepfakeDetector(
        freq_min=freq_min, 
        freq_max=freq_max,
        confidence_threshold=0.6
    )
    # Keep a reference to the FFT/frequencies used for visualization
    saved_fft = all_fft[0]
    saved_frequencies = all_frequencies[0]

    detection_result = detector.detect(
        saved_fft, 
        saved_frequencies, 
        freq_min, 
        freq_max,
        video_frames=None,  # Don't pass video_frames to save memory
        detailed=True
    )
    # Free large arrays after creating saved references
    del all_fft, all_frequencies
    gc.collect()

# Collapse laplacian pyramid to generate final video
print("Rebuilding final video...")
amplified_frames = pyramids.collapse_laplacian_video_pyramid(lap_video, frame_ct)

# Output results based on mode
if MODE == 'heartrate':
    print("Heart rate: ", heart_rate, "bpm")
elif MODE == 'deepfake':
    deepfake_detector.print_detection_report(detection_result)
    
    # Optional: Create visualization
    try:
        import matplotlib
        matplotlib.use('TkAgg')  # or 'Qt5Agg' depending on your system
        # Use saved FFT/frequencies from detection if available
        if 'saved_fft' in locals() and 'saved_frequencies' in locals():
            detector.visualize_detection(saved_fft, saved_frequencies, detection_result, 
                                        save_path='deepfake_analysis.png')
        else:
            print("No FFT data available for visualization")
    except ImportError:
        print("Matplotlib not available for visualization")

# print("Displaying final video...")

# for frame in amplified_frames:
#     # Add detection result overlay if in deepfake mode
#     if MODE == 'deepfake' and detection_result:
#         display_frame = frame.copy()
#         verdict = detection_result['verdict']
#         confidence = detection_result['confidence']
#         color = (0, 255, 0) if detection_result['is_real'] else (0, 0, 255)
        
#         cv2.putText(display_frame, f"{verdict}", (10, 30), 
#                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
#         cv2.putText(display_frame, f"Confidence: {confidence:.2%}", (10, 60), 
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
#         cv2.imshow("frame", display_frame)
#     else:
#         cv2.imshow("frame", frame)
    
#     cv2.waitKey(20)


