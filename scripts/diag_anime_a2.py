import argparse
import os
import sys
import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend import server
from backend.vision.actor_tracker import detect_with_scores

GROUPS = {
    'Head': [0, 1, 2, 3, 4],
    'Torso': [5, 6, 11, 12],
    'Arms': [5, 6, 7, 8, 9, 10],
    'Legs': [11, 12, 13, 14, 15, 16],
}


def load_frames(path, num_frames):
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.jpg', '.jpeg', '.png', '.webp', '.bmp'):
        img = cv2.imread(path)
        return [(0, img)] if img is not None else []
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idxs = [int(i) for i in np.linspace(0, max(0, total - 1), min(num_frames, max(1, total)))]
    out = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if ok and fr is not None:
            out.append((idx, fr))
    cap.release()
    return out


def resize_max(img, max_side=1280):
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img
    scale = max_side / float(m)
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('media')
    ap.add_argument('--frames', type=int, default=5)
    ap.add_argument('--max-actors', type=int, default=2)
    args = ap.parse_args()

    frames = load_frames(args.media, args.frames)
    if not frames:
        print(f'[ERROR] Cannot read media: {args.media}')
        sys.exit(1)

    det_model, pose_model = server.get_rtmw3d_models()
    thresholds = [0.35, 0.25, 0.15, 0.10]
    out_dir = os.path.join(ROOT, 'workspace_data', 'diag_a2')
    os.makedirs(out_dir, exist_ok=True)
    left_idxs = {1, 3, 5, 7, 9, 11, 13, 15}
    right_idxs = {2, 4, 6, 8, 10, 12, 14, 16}
    edges = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

    for fidx, raw in frames:
        work = resize_max(raw, 1280)
        h, w = work.shape[:2]
        print(f'\n=== Frame {fidx} ({w}x{h}) ===')
        best_boxes = None
        for thr in thresholds:
            boxes, scores = detect_with_scores(det_model, work, low_thresh=thr)
            filtered = server.filter_valid_bboxes(boxes, w, h, max_actors=args.max_actors)
            score_str = [round(float(s), 3) for s in scores] if len(scores) else []
            print(f'  thr={thr:.2f} | raw={len(boxes)} | scores={score_str} | filtered={len(filtered)}')
            if abs(thr - 0.15) < 1e-6:
                best_boxes = filtered

        vis_img = work.copy()
        if best_boxes is not None and len(best_boxes) > 0:
            pose_out = pose_model(work, bboxes=best_boxes)
            kps_scores, k2d = pose_out[1], pose_out[2]
            for ai, box in enumerate(best_boxes):
                x1, y1, x2, y2 = [float(v) for v in box[:4]]
                cx = (x1 + x2) * 0.5 / max(1, w)
                bw, bh = int(x2 - x1), int(y2 - y1)
                sc = kps_scores[ai] if ai < len(kps_scores) else []
                pts2d = k2d[ai] if ai < len(k2d) else []
                cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 220, 0), 2)
                cv2.putText(vis_img, f'A{ai + 1}', (int(x1) + 4, max(18, int(y1) + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 0), 2)
                for a, b in edges:
                    if a < len(pts2d) and b < len(pts2d):
                        col = (0, 220, 0) if (a in left_idxs and b in left_idxs) else ((0, 140, 255) if (a in right_idxs and b in right_idxs) else (220, 220, 220))
                        cv2.line(vis_img, (int(pts2d[a][0]), int(pts2d[a][1])), (int(pts2d[b][0]), int(pts2d[b][1])), col, 2)
                for k in range(min(17, len(pts2d))):
                    col = (0, 220, 0) if k in left_idxs else ((0, 140, 255) if k in right_idxs else (255, 255, 255))
                    cv2.circle(vis_img, (int(pts2d[k][0]), int(pts2d[k][1])), 3, col, -1)
                g_str = []
                for gname, idxs in GROUPS.items():
                    vals = [float(sc[k]) for k in idxs if k < len(sc)]
                    avg = sum(vals) / len(vals) if vals else 0.0
                    g_str.append(f'{gname}={avg:.3f}')
                print(f'  Actor #{ai + 1}: cx={cx:.3f} size={bw}x{bh} | ' + ' | '.join(g_str))
        else:
            print('  [Pose] No filtered bboxes at thr=0.15')
        cv2.imwrite(os.path.join(out_dir, f'frame_{fidx}.jpg'), vis_img)
    print(f'\n[SAVED] {out_dir}')


if __name__ == '__main__':
    main()
