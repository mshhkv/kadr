"""Windows / Linux matte, boxes and pose backend for Kadr (speaks the wire protocol of kadr/matte.swift):
    matte_tool.py W H person|subject|soft [x y]     BGRA frames on stdin → 8-bit gray mattes on stdout
    matte_tool.py W H boxes person|subject          BGRA frames on stdin → «cx cy x0 y0 x1 y1 share fx fy fw fh» per frame
    matte_tool.py W H pose                          BGRA frames on stdin → «joint x y conf» lines + «end» per frame

Models live locally in ~/.kadr/models/ and run on GPU via ONNX Runtime (DirectML / CUDA) + MediaPipe / OpenCV:
  - rvm_mobilenetv3_fp32.onnx       recurrent human video matting (person / soft)
  - face_detection_yunet_2023mar.onnx  face box & human verification
  - depth_anything_v2_vits.onnx     depth cue for general salient subject segmentation
"""
import os, sys
import numpy as np
import cv2

MODELS = os.path.expanduser('~/.kadr/models')
RVM_PATH = os.path.join(MODELS, 'rvm_mobilenetv3_fp32.onnx')
YUNET_PATH = os.path.join(MODELS, 'face_detection_yunet_2023mar.onnx')
DEPTH_PATH = os.path.join(MODELS, 'depth_anything_v2_vits.onnx')


def _ort_session(path):
    if not os.path.exists(path):
        return None
    import onnxruntime as ort
    avail = ort.get_available_providers()
    provs = [p for p in ('CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider') if p in avail] or avail
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(path, sess_options=opts, providers=provs)


class FacePoseHelper:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self._yunet = None
        self._pose = None
        self._pose_tried = False
        if os.path.exists(YUNET_PATH):
            try:
                self._yunet = cv2.FaceDetectorYN.create(YUNET_PATH, '', (w, h), 0.55, 0.3, 50)
            except Exception:
                self._yunet = None

    def largest_face(self, bgr):
        """→ (x, y, w, h, score) of largest face, or None"""
        if self._yunet is None:
            return None
        self._yunet.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = self._yunet.detect(bgr)
        if faces is None or not len(faces):
            return None
        best = max(faces, key=lambda f: float(f[2] * f[3]))
        return float(best[0]), float(best[1]), float(best[2]), float(best[3]), float(best[14])

    def pose_landmarks(self, rgb):
        """MediaPipe Pose landmarks → dict {name: (x, y, conf)} in pixel coords, or {}"""
        if not self._pose_tried:
            self._pose_tried = True
            try:
                import mediapipe as mp
                if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'pose'):
                    self._pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.6)
            except Exception:
                self._pose = None
        if self._pose is None:
            return {}
        res = self._pose.process(rgb)
        if not res or not res.pose_landmarks:
            return {}
        lm = res.pose_landmarks.landmark
        H, W = rgb.shape[:2]
        # require realistic human torso+head confidence so flat stick-figure silhouettes are not hallucinated
        vis_core = [lm[i].visibility for i in (0, 11, 12)]
        if sum(v > 0.55 for v in vis_core) < 2:
            return {}
        # MediaPipe indices: 0 nose, 2 left_eye, 5 right_eye, 7 left_ear, 8 right_ear, 9 mouth_l, 10 mouth_r,
        # 11 left_shoulder, 12 right_shoulder, 13 left_elbow, 14 right_elbow, 15 left_wrist, 16 right_wrist,
        # 23 left_hip, 24 right_hip, 25 left_knee, 26 right_knee, 27 left_ankle, 28 right_ankle
        # Note: matte.swift uses _a for person's left and _b for person's right
        MAP = {
            'nose': 0, 'eye_a': 2, 'eye_b': 5, 'ear_a': 7, 'ear_b': 8,
            'shoulder_a': 11, 'shoulder_b': 12, 'elbow_a': 13, 'elbow_b': 14,
            'wrist_a': 15, 'wrist_b': 16, 'hip_a': 23, 'hip_b': 24,
            'knee_a': 25, 'knee_b': 26, 'ankle_a': 27, 'ankle_b': 28,
        }
        out = {}
        for name, idx in MAP.items():
            p = lm[idx]
            if p.visibility >= 0.45 and 0.0 <= p.x <= 1.0 and 0.0 <= p.y <= 1.0:
                out[name] = (p.x * W, p.y * H, float(p.visibility))
        if 'shoulder_a' in out and 'shoulder_b' in out:
            sa, sb = out['shoulder_a'], out['shoulder_b']
            out['neck'] = ((sa[0] + sb[0]) * 0.5, (sa[1] + sb[1]) * 0.5, min(sa[2], sb[2]))
        if 'hip_a' in out and 'hip_b' in out:
            ha, hb = out['hip_a'], out['hip_b']
            out['root'] = ((ha[0] + hb[0]) * 0.5, (ha[1] + hb[1]) * 0.5, min(ha[2], hb[2]))
        if lm[9].visibility >= 0.45 and lm[10].visibility >= 0.45:
            out['mouth'] = ((lm[9].x + lm[10].x) * 0.5 * W, (lm[9].y + lm[10].y) * 0.5 * H, float(min(lm[9].visibility, lm[10].visibility)))
        return out


class PersonSegmenter:
    def __init__(self, w, h, helper):
        self.w, self.h, self.helper = w, h, helper
        self.sess = _ort_session(RVM_PATH)
        self.rec = [np.zeros((1, 1, 1, 1), np.float32) for _ in range(4)]
        short = min(w, h)
        self.ds = np.array([min(1.0, max(0.125, 512.0 / max(short, 1)))], np.float32)
        self.human_streak = 0
        self.frame_idx = 0

    def step(self, bgr, soft=False):
        self.frame_idx += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.sess is None:
            return np.zeros((self.h, self.w), np.uint8)
        src = (rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
        _, pha, r1, r2, r3, r4 = self.sess.run(None, {
            'src': src, 'r1i': self.rec[0], 'r2i': self.rec[1], 'r3i': self.rec[2], 'r4i': self.rec[3],
            'downsample_ratio': self.ds,
        })
        self.rec = [r1, r2, r3, r4]
        alpha = pha[0, 0]
        cover = float((alpha > 0.35).mean())
        if cover < 0.003:
            self.human_streak = max(0, self.human_streak - 1)
            return np.zeros((self.h, self.w), np.uint8)
        # Verify an actual human is present (face or pose) on first detection and periodically so non-human 3D objects don't trigger RVM
        if self.human_streak <= 0 or self.frame_idx % 8 == 1:
            has_face = self.helper.largest_face(bgr) is not None
            has_pose = False if has_face else bool(self.helper.pose_landmarks(rgb))
            if has_face or has_pose:
                self.human_streak = 16
            else:
                self.human_streak = max(0, self.human_streak - 4)
        if self.human_streak <= 0:
            return np.zeros((self.h, self.w), np.uint8)
        if soft:
            return np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
        sharp = np.clip((alpha - 0.18) / 0.64, 0.0, 1.0)
        return np.clip(np.round(sharp * 255.0), 0, 255).astype(np.uint8)


class SubjectSegmenter:
    """General salient foreground object cut-out: quadratic CIE-Lab background surface model fit from the frame border +
    OpenCV GrabCut silhouette refinement + temporal & point tracking."""
    def __init__(self, w, h, point=None):
        self.w, self.h = w, h
        self.point = point                                     # (x, y) in frame px if tracking one specific object
        self.prev_mask = None
        self.lost = False

    def _fit_bg_lab(self, lab):
        H, W = lab.shape[:2]
        bw = max(6, min(H, W) // 18)
        bmask = np.zeros((H, W), bool)
        bmask[:bw, :] = bmask[-bw:, :] = bmask[:, :bw] = bmask[:, -bw:] = True
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        yn, xn = (yy / max(H - 1, 1)) * 2.0 - 1.0, (xx / max(W - 1, 1)) * 2.0 - 1.0
        r2 = xn * xn + yn * yn
        Phi = np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn, r2 * r2], -1)   # models linear, vignette & radial backdrops
        B = Phi[bmask]
        Y = lab[bmask].astype(np.float32)
        # 2-pass Huber/IRLS fit on border pixels so even an object touching one border edge doesn't skew the wall model
        w = np.ones(len(B), np.float32)
        coef = None
        for _ in range(3):
            Bw = B * w[:, None]
            coef, _, _, _ = np.linalg.lstsq(Bw, Y * w[:, None], rcond=None)
            err = np.linalg.norm(B @ coef - Y, axis=1)
            med = max(4.0, float(np.median(err)) * 1.8)
            w = np.clip(med / np.maximum(err, 1e-3), 0.05, 1.0)
        pred = Phi @ coef
        diff = np.linalg.norm(lab.astype(np.float32) - pred, axis=-1)
        b_err = np.linalg.norm(B @ coef - Y, axis=1)
        noise_sigma = max(4.5, float(np.percentile(b_err, 85)))
        return diff, noise_sigma, bw

    def step(self, bgr):
        if self.lost:
            return np.zeros((self.h, self.w), np.uint8)
        H, W = self.h, self.w
        scale = min(1.0, 540.0 / max(W, H))
        sw, sh = (W, H) if scale >= 0.99 else (max(32, int(round(W * scale))), max(32, int(round(H * scale))))
        small = bgr if (sw, sh) == (W, H) else cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        smooth_bgr = cv2.bilateralFilter(small, 7, 28, 28)
        lab = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2Lab)
        diff, sigma, bw = self._fit_bg_lab(lab)

        fg_seed = diff > max(15.0, sigma * 2.5)
        pr_fg = diff > max(10.0, sigma * 1.55)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_seed = cv2.morphologyEx(fg_seed.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
        if fg_seed.sum() < 16:
            if self.point is not None:
                self.lost = True
            return np.zeros((H, W), np.uint8)

        gc = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
        edge_b = max(2, bw // 2)
        gc[:edge_b, :] = gc[-edge_b:, :] = gc[:, :edge_b] = gc[:, -edge_b:] = cv2.GC_BGD
        gc[diff < max(6.5, sigma * 1.05)] = cv2.GC_BGD
        gc[pr_fg] = cv2.GC_PR_FGD
        gc[fg_seed] = cv2.GC_FGD
        if self.prev_mask is not None:
            pm = cv2.resize(self.prev_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
            dil = cv2.dilate(pm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
            gc[dil & (gc == cv2.GC_PR_BGD) & (diff > sigma * 1.15)] = cv2.GC_PR_FGD

        bgd_m = np.zeros((1, 65), np.float64)
        fgd_m = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(smooth_bgr, gc, None, bgd_m, fgd_m, 2, cv2.GC_INIT_WITH_MASK)
            mask = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
        except cv2.error:
            mask = pr_fg.astype(np.uint8)

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
        if (sw, sh) != (W, H):
            mask = (cv2.resize(mask * 255, (W, H), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num <= 1:
            if self.point is not None:
                self.lost = True
            return np.zeros((H, W), np.uint8)

        if self.point is not None:
            px = min(max(int(round(self.point[0])), 0), W - 1)
            py = min(max(int(round(self.point[1])), 0), H - 1)
            if self.prev_mask is None:
                cid = int(labels[py, px])
                if cid == 0:
                    self.lost = True
                    return np.zeros((H, W), np.uint8)
                keep = (labels == cid)
            else:
                prev_b = self.prev_mask > 127
                best_cid, best_ov = 0, 0
                for cid in range(1, num):
                    ov = int(((labels == cid) & prev_b).sum())
                    if ov > best_ov:
                        best_ov, best_cid = ov, cid
                if best_cid == 0:
                    cid = int(labels[py, px])
                    best_cid = cid
                if best_cid == 0:
                    self.lost = True
                    return np.zeros((H, W), np.uint8)
                keep = (labels == best_cid)
            ys, xs = np.nonzero(keep)
            if len(xs):
                self.point = (float(xs.mean()), float(ys.mean()))
        else:
            # Keep significant salient components (drop tiny stray dust specks < 2% of largest component)
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_a = int(areas.max())
            if max_a < max(24, int(W * H * 0.0008)):
                return np.zeros((H, W), np.uint8)
            good = {cid for cid in range(1, num) if stats[cid, cv2.CC_STAT_AREA] >= max(20, max_a * 0.05)}
            keep = np.isin(labels, list(good))

        # Fill small internal holes inside each chosen component and anti-alias 1 px rim
        out = (keep.astype(np.uint8) * 255)
        cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(out)
        cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
        out = cv2.GaussianBlur(filled, (3, 3), 0.65)
        self.prev_mask = out
        return out


def main():
    a = sys.argv[1:]
    w, h = int(a[0]), int(a[1])
    boxes, pose_mode, faces_mode = a[2] == 'boxes', a[2] == 'pose', a[2] == 'faces'
    what = (a[3] if len(a) > 3 else 'person') if boxes else a[2]
    point = (int(a[3]), int(a[4])) if not (boxes or pose_mode or faces_mode) and len(a) > 4 else None

    helper = FacePoseHelper(w, h)
    person_seg = PersonSegmenter(w, h, helper) if (what in ('person', 'soft') and not (pose_mode or faces_mode)) else None
    subj_seg = SubjectSegmenter(w, h, point) if (what == 'subject' and not (pose_mode or faces_mode)) else None

    src, out = sys.stdin.buffer, sys.stdout.buffer
    n = empty = 0
    cover = 0.0
    frame_bytes = w * h * 4

    while True:
        raw = src.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        bgra = np.frombuffer(raw, np.uint8).reshape(h, w, 4)
        bgr = np.ascontiguousarray(bgra[..., :3])
        n += 1

        if faces_mode:
            face = helper.largest_face(bgr)
            if face is None:
                empty += 1
                out.write(b'-1.0 -1.0 -1.0 -1.0\n')
            else:
                cover += (face[2] * face[3]) / max(1.0, float(w * h))
                out.write(f'{face[0]:.1f} {face[1]:.1f} {face[2]:.1f} {face[3]:.1f}\n'.encode())
            continue

        if pose_mode:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            joints = helper.pose_landmarks(rgb)
            face = helper.largest_face(bgr)
            if not joints and not face:
                empty += 1
            else:
                cover += 0.2
                for k, (jx, jy, jc) in joints.items():
                    out.write(f'{k} {jx:.1f} {jy:.1f} {jc:.3f}\n'.encode())
                if face is not None:
                    fx, fy, fw, fh, fc = face
                    out.write(f'face {fx + fw * 0.5:.1f} {fy + fh * 0.5:.1f} {fc:.3f}\n'.encode())
                    out.write(f'crown {fx + fw * 0.5:.1f} {max(0.0, fy - fh * 0.12):.1f} {fc:.3f}\n'.encode())
                    out.write(f'chin {fx + fw * 0.5:.1f} {min(float(h), fy + fh * 1.02):.1f} {fc:.3f}\n'.encode())
            out.write(b'end\n')
            continue

        m = subj_seg.step(bgr) if what == 'subject' else person_seg.step(bgr, soft=(what == 'soft'))
        on = m > 127
        ys, xs = np.nonzero(on)
        empty += not len(xs)
        sh = len(xs) / (w * h)
        cover += sh

        if boxes:
            row = f'{xs.mean():.1f} {ys.mean():.1f} {xs.min()} {ys.min()} {xs.max()} {ys.max()} {sh:.5f}' if len(xs) else '-1 -1 -1 -1 -1 -1 0'
            face = helper.largest_face(bgr) if what != 'subject' else None
            frow = f' {face[0]:.1f} {face[1]:.1f} {face[2]:.1f} {face[3]:.1f}' if face is not None else ' -1.0 -1.0 -1.0 -1.0'
            out.write((row + frow + '\n').encode())
        else:
            out.write(m.tobytes())
            if n % 25 == 0:
                print(f'frames {n}', file=sys.stderr)

    out.flush()
    print(f'done {n} empty {empty} cover {cover / n if n else 0}', file=sys.stderr)


if __name__ == '__main__':
    main()
