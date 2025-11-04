import cv2
import numpy as np


# Build Gaussian image pyramid (memory optimized)
def build_gaussian_pyramid(img, levels):
    float_img = img.astype(np.float32) if img.dtype != np.float32 else img
    pyramid = [float_img]

    for i in range(levels-1):
        float_img = cv2.pyrDown(float_img)
        pyramid.append(float_img)

    return pyramid


# Build Laplacian image pyramid from Gaussian pyramid
def build_laplacian_pyramid(img, levels):
    gaussian_pyramid = build_gaussian_pyramid(img, levels)
    laplacian_pyramid = []

    for i in range(levels-1):
        upsampled = cv2.pyrUp(gaussian_pyramid[i+1])
        (height, width, depth) = upsampled.shape
        gaussian_pyramid[i] = cv2.resize(gaussian_pyramid[i], (height, width))
        diff = cv2.subtract(gaussian_pyramid[i],upsampled)
        laplacian_pyramid.append(diff)

    laplacian_pyramid.append(gaussian_pyramid[-1])

    return laplacian_pyramid


# Build video pyramid by building Laplacian pyramid for each frame (memory optimized)
def build_video_pyramid(frames):
    lap_video = []
    num_frames = len(frames)
    
    # Build first pyramid to get dimensions
    first_pyramid = build_laplacian_pyramid(frames[0], 3)
    
    # Pre-allocate arrays with float32 to save memory
    for j in range(3):
        shape = (num_frames, first_pyramid[j].shape[0], first_pyramid[j].shape[1], 3)
        lap_video.append(np.zeros(shape, dtype=np.float32))
        lap_video[j][0] = first_pyramid[j]
    
    # Process remaining frames
    for i in range(1, num_frames):
        pyramid = build_laplacian_pyramid(frames[i], 3)
        for j in range(3):
            lap_video[j][i] = pyramid[j]
        
        # Clear pyramid to free memory
        del pyramid
        
        # Print progress every 10 frames
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{num_frames} frames...")

    return lap_video


# Collapse video pyramid by collapsing each frame's Laplacian pyramid (memory optimized)
def collapse_laplacian_video_pyramid(video, frame_ct):
    collapsed_video = []

    for i in range(frame_ct):
        prev_frame = video[-1][i].astype(np.float32)

        for level in range(len(video) - 1, 0, -1):
            pyr_up_frame = cv2.pyrUp(prev_frame)
            (height, width, depth) = pyr_up_frame.shape
            prev_level_frame = video[level - 1][i]
            prev_level_frame = cv2.resize(prev_level_frame, (height, width))
            prev_frame = pyr_up_frame + prev_level_frame
            # Free intermediate data
            del pyr_up_frame

        # Normalize pixel values
        min_val = min(0.0, prev_frame.min())
        prev_frame = prev_frame + min_val
        max_val = max(1.0, prev_frame.max())
        prev_frame = prev_frame / max_val
        prev_frame = prev_frame * 255

        prev_frame = cv2.convertScaleAbs(prev_frame)
        collapsed_video.append(prev_frame)

    return collapsed_video
