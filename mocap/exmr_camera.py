"""Preserve the evaluated camera pixels while using ExMR's public SimpleVO.

The input is RGB MoCap's already rotated, constant-frame-rate working video,
not the user's original file. The estimator and its matching settings are
unchanged. The small upstream frame_reader extension is explicit in provenance.
"""
import numpy as np

def rotations(video_path, frame_count, manual=None):
    import imageio.v3 as iio
    from exmr.preprocessing import visual_odometry as vo
    def pixels(indices):
        wanted=list(indices)
        if not wanted:return
        iterator=iio.imiter(video_path,plugin='pyav',thread_type='FRAME',
            filter_sequence=[('scale','iw*0.5:ih*0.5')])
        position=0
        try:
            for index,image in enumerate(iterator):
                if index==wanted[position]:
                    yield np.ascontiguousarray(image[:,:,::-1])
                    position+=1
                    if position==len(wanted):return
            raise ValueError('Canonical camera video has incomplete frames')
        finally:
            close=getattr(iterator,'close',None)
            if close:close()
    if manual is None:
        # The original offline vendor class has no calibration argument.
        return vo.SimpleVO(scale=1.,progress=False,frame_reader=pixels)(frame_count=frame_count)
    return _calibrated_vo(vo, manual, pixels)(frame_count=frame_count)


def _calibrated_vo(vo, lens, pixels):
    """Same pinned SimpleVO calculation with an opt-in measured pinhole camera.

    The cumulative updater cannot replace third_party modules. Keep the vendor
    Auto path untouched; specialize only its pose calculation for Manual. This
    mirrors pinned ExMR SimpleVO.poses (including matching, seeds, interpolation
    and low-inlier behavior). No mutation of vendor classes or global camera
    constructors is needed.
    """
    from .manual_lens import matrix
    matrix(lens, lens.get('width'), lens.get('height'))

    class CalibratedVO(vo.SimpleVO):
        def poses(self, frame_dir=None, *, frame_count=None):
            vo._reset_random_state()
            if frame_count is None:
                paths = vo.frame_paths(frame_dir)
                count = len(paths)
            else:
                if self.frame_reader is None or type(frame_count) is not int or frame_count < 1:
                    raise ValueError("frame_count requires a frame_reader and a positive integer")
                paths = None
                count = frame_count
            sample_idxs = sorted({*range(0, count, self.step), count - 1})
            sources = [paths[i] for i in sample_idxs] if paths is not None else sample_idxs
            frames = [
                vo.cv2.cvtColor(
                    vo.cv2.resize(img, None, fx=self.scale, fy=self.scale,
                                  interpolation=vo.cv2.INTER_AREA),
                    vo.cv2.COLOR_BGR2RGB,
                )
                for img in (self.frame_reader or vo.read_frames)(sources)
            ]
            H, W = frames[0].shape[:2]
            sx, sy = W / lens['width'], H / lens['height']
            camera = vo.pycolmap.Camera(
                camera_id=0, model="SIMPLE_PINHOLE", width=W, height=H,
                params=[lens['f'] * sx, lens['cx'] * sx, lens['cy'] * sy],
            )
            options = vo.pycolmap.TwoViewGeometryOptions(
                min_num_inliers=10,
                min_E_F_inlier_ratio=0.8,
                max_H_inlier_ratio=0.9,
                compute_relative_pose=True,
            )

            T_w2c = [np.eye(4)]
            features = self._features(frames[0])
            for frame in vo.tqdm(frames[1:], desc="Visual odometry", disable=not self.progress):
                prev, features = features, self._features(frame)
                pts0, pts1 = vo._match(prev, features)
                if len(pts0) < options.min_num_inliers:
                    T_w2c.append(T_w2c[-1].copy())
                    continue
                matches = np.stack([np.arange(len(pts0)), np.arange(len(pts0))], axis=-1)
                answer = vo.pycolmap.estimate_calibrated_two_view_geometry(
                    camera, pts0.astype(np.float64), camera, pts1.astype(np.float64),
                    matches=matches, options=options,
                )
                T_delta = np.eye(4)
                T_delta[:3] = answer.cam2_from_cam1.matrix().astype(np.float32)
                T_w2c.append(T_delta @ T_w2c[-1])
            return vo._interpolate_poses(T_w2c, sample_idxs)

    # No calibration argument: supported by both the original offline runtime
    # and newer local research checkouts.
    return CalibratedVO(scale=1.,progress=False,frame_reader=pixels)
