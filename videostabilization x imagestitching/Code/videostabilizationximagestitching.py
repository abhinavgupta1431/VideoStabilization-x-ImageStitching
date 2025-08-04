import cv2
import numpy as np
import os

def record_video(filename='input_video.avi', duration=10, fps=20):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return False
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))
    print("Recording started. Move your webcam to capture the room.")
    start = cv2.getTickCount()
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        out.write(frame)
        cv2.imshow("Recording", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            print("Recording stopped by user")
            break
        elapsed = (cv2.getTickCount() - start) / cv2.getTickFrequency()
        if elapsed > duration:
            print("Recording finished: duration reached")
            break
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    return True

def stabilize_video(input_file, output_file='stabilized_video.avi'):
    cap = cv2.VideoCapture(input_file)
    if not cap.isOpened():
        print(f"Cannot open video file: {input_file}")
        return False

    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_file, fourcc, fps, (w, h))

    _, prev = cap.read()
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)

    transforms = np.zeros((n_frames-1, 3), np.float32)

    print("Calculating transforms for stabilization...")
    for i in range(n_frames - 1):
        ret, curr = cap.read()
        if not ret:
            break
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)

        prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
        if prev_pts is None:
            prev_pts = np.array([[[0,0]]], dtype=np.float32)
        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)

        if curr_pts is None or status is None:
            curr_pts = prev_pts
            status = np.ones((prev_pts.shape[0],1), dtype=np.uint8)

        idx = np.where(status == 1)[0]
        prev_pts = prev_pts[idx]
        curr_pts = curr_pts[idx]

        m, _ = cv2.estimateAffinePartial2D(prev_pts, curr_pts)
        if m is None:
            m = np.eye(2, 3)

        dx = m[0, 2]
        dy = m[1, 2]
        da = np.arctan2(m[1, 0], m[0, 0])

        transforms[i] = [dx, dy, da]
        prev_gray = curr_gray

    trajectory = np.cumsum(transforms, axis=0)

    radius = 30
    def moving_average(curve, radius):
        window_size = 2 * radius + 1
        filter = np.ones(window_size) / window_size
        curve_pad = np.lib.pad(curve, (radius, radius), 'edge')
        curve_smoothed = np.convolve(curve_pad, filter, mode='same')
        return curve_smoothed[radius:-radius]

    smooth_trajectory = np.copy(trajectory)
    for i in range(3):
        smooth_trajectory[:, i] = moving_average(trajectory[:, i], radius)

    difference = smooth_trajectory - trajectory
    transforms_smooth = transforms + difference

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    print("Writing stabilized video...")
    for i in range(n_frames - 1):
        ret, frame = cap.read()
        if not ret:
            break

        dx = transforms_smooth[i, 0]
        dy = transforms_smooth[i, 1]
        da = transforms_smooth[i, 2]

        m = np.array([
            [np.cos(da), -np.sin(da), dx],
            [np.sin(da),  np.cos(da), dy]
        ])

        frame_stabilized = cv2.warpAffine(frame, m, (w, h))
        out.write(frame_stabilized)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Stabilized video saved as {output_file}")
    return True

def extract_frames(video_file, frames_folder='frames'):
    if not os.path.exists(frames_folder):
        os.makedirs(frames_folder)

    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        print(f"Cannot open video file: {video_file}")
        return False

    count = 0
    print(f"Extracting frames to folder: {frames_folder}")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = os.path.join(frames_folder, f"frame_{count:04d}.jpg")
        cv2.imwrite(frame_path, frame)
        count += 1
    cap.release()
    print(f"Extracted {count} frames")
    return True

def stitch_frames(frames_folder='frames', output_file='panorama.jpg', max_frames=30):
    files = sorted([f for f in os.listdir(frames_folder) if f.endswith('.jpg')])
    print(f"Found {len(files)} frames for stitching.")
    if len(files) > max_frames:
        step = max(1, len(files) // max_frames)
        files = files[::step]
        files = files[:max_frames]
    print(f"Using {len(files)} frames for stitching.")
    images = []
    for f in files:
        img = cv2.imread(os.path.join(frames_folder, f))
        if img is not None:
            images.append(img)
        else:
            print(f"Warning: Could not read image {f}")

    if len(images) < 2:
        print("Not enough frames to stitch a panorama.")
        return False

    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, pano = stitcher.stitch(images)

    if status != cv2.Stitcher_OK:
        print(f"Error during stitching panorama: status code {status}")
        if status == cv2.Stitcher_ERR_NEED_MORE_IMAGES:
            print("Need more images or better overlap.")
        elif status == cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL:
            print("Homography estimation failed.")
        else:
            print("Unknown stitching error.")
        return False

    cv2.imwrite(output_file, pano)
    print(f"Panorama saved as {output_file}")
    return True

if __name__ == '__main__':
    if record_video(duration=10):
        if stabilize_video('input_video.avi'):
            if extract_frames('stabilized_video.avi'):
                success = stitch_frames()
                if not success:
                    print("Panorama stitching failed.")
                else:
                    print("Panorama stitching succeeded!")
