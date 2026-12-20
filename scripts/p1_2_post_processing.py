import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def repair_black_mamba_turn(raw_seq, frame_ids):
    """Blend the brief tracking reversal between two verified source frames."""
    seq = raw_seq.copy()
    anchors = [np.flatnonzero(frame_ids == frame) for frame in (942, 947)]
    if any(len(indices) != 1 for indices in anchors):
        return seq

    first, last = (indices[0] for indices in anchors)
    middle = slice(first + 1, last)
    # Apply only when both the shoulder and hip ordering reverse together.
    reversed_torso = ((seq[middle, 11, 0] < seq[middle, 12, 0]) &
                      (seq[middle, 23, 0] < seq[middle, 24, 0]))
    if reversed_torso.any():
        weight = ((frame_ids[middle] - 942) / (947 - 942))[:, None, None]
        seq[middle] = (1 - weight) * seq[first] + weight * seq[last]
    return seq


def create_height_corrected_target(raw_seq):
    """손, 무릎, 발의 최저점을 바닥에 맞추고 관절 사이 거리를 보존한다."""
    seq = raw_seq.copy()
    contact_ids = [15, 16, 17, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30, 31, 32]
    ground_y = seq[:, contact_ids, 1].min(axis=1)
    seq[:, :, 1] -= ground_y[:, None]
    return seq


def blend_knee_landing(seq, frame_ids):
    """Ease into the verified landing pose and retain the two leg segment lengths."""
    first = np.flatnonzero(frame_ids == 294)
    last = np.flatnonzero(frame_ids == 306)
    if not first.size or not last.size:
        return
    start, end = seq[first[0]].copy(), seq[last[0]].copy()
    for i in np.flatnonzero((frame_ids > 294) & (frame_ids < 306)):
        u = (frame_ids[i] - 294) / 12
        w = u * u * (3 - 2 * u)
        pose = seq[i]
        # 골반 중심의 수직 이동을 몸 전체에 적용한다.
        hip_y = (1 - w) * start[23:25, 1].mean() + w * end[23:25, 1].mean()
        pose[:, 1] += hip_y - pose[23:25, 1].mean()
        for hip, knee, ankle in [(23, 25, 27), (24, 26, 28)]:
            old_ankle = pose[ankle].copy()
            for a, b in [(hip, knee), (knee, ankle)]:
                v, z = start[b] - start[a], end[b] - end[a]
                vec = (1 - w) * v + w * z
                length = (1 - w) * np.linalg.norm(v) + w * np.linalg.norm(z)
                pose[b] = pose[a] + vec * length / max(np.linalg.norm(vec), 1e-8)
            pose[[ankle + 2, ankle + 4]] += pose[ankle] - old_ankle
        # 보간 중 발이나 무릎이 지면 아래로 내려가는 것을 막는다.
        pose[:, 1] -= min(0., pose[25:33, 1].min())


def restore_black_mamba_floor(seq, frame_ids):
    """〈Black Mamba〉 양손 지지 구간. 번호는 원본 60fps 프레임 기준."""
    result = seq.copy()
    # 200px 너비로 본 원본에서 허리띠 중앙을 읽은 근사 x 좌표.
    # 정면 자세의 어깨 폭(약 45px)을 같은 구간 3D 어깨 폭과 대응시킨다.
    keys = [174, 180, 192, 204, 216, 228, 240, 252, 264, 276, 288, 300]
    hip_px = [82, 84, 88, 89, 86, 89, 95, 107, 120, 133, 142, 148]
    planted = (frame_ids >= 180) & (frame_ids <= 192)
    if not planted.any():
        return result
    shoulder_width = np.linalg.norm(seq[planted, 11] - seq[planted, 12], axis=1)
    metres_per_px = np.median(shoulder_width) / 45
    # 착지 후에도 원본의 허리 중앙을 따라가며 다음 선 자세로 연결한다.
    keys += [306, 318, 330, 345, 360, 375, 390, 410, 435, 450, 480, 510, 540, 600, 720, 900]
    hip_px += [150, 154, 155, 161, 162, 163, 157, 150, 142, 140, 137, 123, 130, 120, 118, 90]
    keys += [1080, 1260, 1440]
    hip_px += [98, 102, 82]
    blend_knee_landing(result, frame_ids)
    root_dx = (np.interp(frame_ids, keys, hip_px) - hip_px[0]) * metres_per_px
    result[:, :, 0] += root_dx[:, None]

    from scipy.optimize import least_squares

    hands = [[15, 17, 19, 21], [16, 18, 20, 22]]
    anchors = [np.median(result[planted][:, hand[1:]].mean(axis=1), axis=0)
               for hand in hands]
    contact = np.array([np.interp(frame_ids, [173, 180, end, end + 6], [0, 1, 1, 0])
                        for end in [294, 282]]).T
    def contact_weight(start, planted_at, lift, end):
        w = np.interp(frame_ids, [start, planted_at, lift, end], [0, 1, 1, 0])
        return w * w * (3 - 2 * w)

    landing = (frame_ids >= 306) & (frame_ids <= 312)
    knee_weight = contact_weight(299, 306, 410, 420)
    hand_weight = contact_weight(300, 306, 391, 400)
    if landing.any():
        knee_anchor = np.median(result[landing, 25], axis=0)
        knee_anchor[1] = 0
        for i in np.flatnonzero(knee_weight):
            pose = result[i]
            knee = pose[25].copy()
            target = knee + knee_weight[i] * (knee_anchor - knee)
            # 무릎을 고정하면서 허벅지 길이를 유지할 수 있는 가장 가까운 골반 위치.
            axis = pose[23] - target
            thigh = np.linalg.norm(pose[23] - knee)
            hip_shift = target + axis * thigh / max(np.linalg.norm(axis), 1e-8) - pose[23]
            pose += hip_shift
            pose[[25, 27, 29, 31]] += target - pose[25]
            # 반대발이 원본에서 지지하는 착지 직후에만 발끝 높이를 맞춘다.
            support = knee_weight[i] * np.interp(frame_ids[i], [321, 331], [1., 0.])
            if support:
                hip, joint, ankle = pose[[24, 26, 28]]
                foot_shift = -support * pose[[28, 30, 32], 1].min()
                goal = ankle + [0., foot_shift, 0.]
                axis = goal - hip
                distance = np.linalg.norm(axis)
                upper, lower = np.linalg.norm(joint - hip), np.linalg.norm(ankle - joint)
                if distance > 1e-8 and min(upper, lower) > 1e-8:
                    direction = axis / distance
                    bend = joint - hip - np.dot(joint - hip, direction) * direction
                    reach = np.clip(distance, max(abs(upper - lower), 1e-8), upper + lower)
                    along = (upper**2 - lower**2 + reach**2) / (2 * reach)
                    if np.linalg.norm(bend) > 1e-8:
                        pose[26] = hip + along * direction + np.sqrt(max(0., upper**2 - along**2)) * bend / np.linalg.norm(bend)
                        pose[[28, 30, 32]] += hip + reach * direction - ankle
        new_anchor = np.median(result[landing][:, hands[0][1:]].mean(axis=1), axis=0)
    else:
        hand_weight[:] = 0
        new_anchor = anchors[0]
    # 양손 목표를 먼저 정하고, 어깨와 팔꿈치를 함께 풀어 팔·몸통 길이를 유지한다.
    edges = [(11, 12), (11, 23), (12, 24), (11, 24), (12, 23),
             (11, 13), (13, 15), (12, 14), (14, 16)]
    a, b = np.array(edges).T
    for i in np.flatnonzero(np.maximum(contact.max(axis=1), hand_weight)):
        pose = result[i]
        original = pose.copy()
        lengths = np.linalg.norm(original[a] - original[b], axis=1)
        for hand, anchor, weight in zip(hands, anchors, contact[i]):
            if hand == hands[0] and hand_weight[i] > 0:
                anchor, weight = new_anchor, hand_weight[i]
            fingers = pose[hand[1:]]
            shift = anchor - fingers.mean(axis=0)
            shift[1] = -fingers[:, 1].min()
            pose[hand] += weight * shift

        def residual(values):
            joints = pose.copy()
            joints[11:15] = values.reshape(4, 3)
            length_error = np.linalg.norm(joints[a] - joints[b], axis=1) - lengths
            pose_error = joints[11:15] - original[11:15]
            return np.r_[length_error * 20, pose_error.ravel()]

        fit = least_squares(residual, original[11:15].ravel(), max_nfev=45)
        pose[11:15] = fit.x.reshape(4, 3)
        # 어깨를 따라 얼굴의 위치도 함께 이동한다.
        pose[:11] += (pose[11:13] - original[11:13]).mean(axis=0)
    return result


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*.npz")), key=os.path.getmtime)
    print(f"Found {len(paths)} raw keypoint files")

    if not paths:
        print(f"No input .npz files found in: {RAW_KEYPOINTS_DIR}")
        print("Create raw keypoints first; preview was not started.")
        return

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        frame_ids = None
        motion = raw_seq
        if base == '[FANCAM]_Black_Mamba_블랙맘바_-_aespa_에스파ㅣDANCE_MIRRORED_안무_거울모드_커버댄스_세로_직캠':
            with np.load(path, allow_pickle=True) as archive:
                frame_ids = np.unique(archive["data"][:, 0].astype(int))
            motion = repair_black_mamba_turn(raw_seq, frame_ids)
        target_seq = create_height_corrected_target(motion)
        if frame_ids is not None:
            target_seq = restore_black_mamba_floor(target_seq, frame_ids)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

    print("\nDone processing all keypoint files.")

    # Preview the result of the most recently updated input video.
    preview_base = os.path.basename(paths[-1]).replace(".npz", "")
    preview_path = os.path.join(OUT_DIR, f"{preview_base}_target.npy")
    raw = np.load(preview_path)
    print(f"Previewing: {preview_path}")
    print(raw.shape)
    vis = PoseViser(fps=60)
    vis.play_sequence(raw)


if __name__ == "__main__":
    main()
