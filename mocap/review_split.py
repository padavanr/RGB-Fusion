"""An optional camera on the scene that was actually painted by the editor.
Only the primary resolves tracks, requests character frames and edits the project.
The extra widget owns its own camera, GL context and derived renderer caches.
"""
from contextlib import contextmanager
from copy import copy
from math import radians, tan

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QSplitter

from .language import localized
from .viewport import OPENGL_VIEW, MotionView


# Borrow data only for a synchronous GUI-thread paint, never mapped-file ownership,
# mutable renderer dictionaries, edit gizmos, or the primary camera.
_BORROW = """
joints first_person_hands first_person_bones first_person_head first_person_arms
first_person_mano show_mano rotations mesh_frames mesh_asset mesh_binding body_color
path floor grid_floor body_height scene_span follow show_grid show_correction_floor
correction_floor correction_floor_auto correction_floor_pending correction_floor_enabled
correction_floor_applicable show_trajectory show_foot_locks body_contacts
show_body_contact_labels show_names show_cameras camera_records camera_message
camera_translation_scale actor_name scene_names foot_lock_activity hand_lock_activity
foot_lock_levels people_scene people_mode scene_message single_actor_visible scene_visible
scene_colors scene_selected render_mode show_bones target_frames target_asset raw_asset
native_vertices native_required show_faces face_archive object_contacts_selected
object_workspace character_workspace
""".split()


def _scene_key(v):
    # A primary can replace/unmap a result before Qt processes a queued paint.
    return (v.path, id(v.joints), id(v.people_scene), id(v.target_frames),
            id(v.mesh_frames), id(v.native_vertices), id(v.face_archive),
            id(v.mesh_asset), id(v.target_asset), id(v.raw_asset))


class ReviewView(MotionView):
    def __init__(self, source):
        super().__init__()
        self._source = source
        self._review_packet = None
        self._received = self._camera_root = self._asset_key = None
        self._review_span = 1.7
        self.setMinimumWidth(96)
        self.setFocusPolicy(Qt.NoFocus)
        self.set_view('Front' if source.view_name in ('Right', 'Left') else 'Right', fit=False)
        self.auto_fit = True

    def present(self, packet):
        source = self._source
        if source is None:
            return
        key = _scene_key(source)
        token = (source._review_revision, key, source.index, source.scene_time)
        if token == self._received:
            return  # compositor/expose paints do not create an update loop
        # The lists contain prepared draw inputs. In particular these are *not*
        # callbacks that can request a decode, capture, or second timeline seek.
        self._review_packet = packet
        self._received = token
        self.index, self.scene_time = source.index, source.scene_time
        scene = source.people_scene
        root = (source.path.parent if source.path is not None else None,
                getattr(scene, 'root', None), source._camera_initialized)
        self._review_span = max(.01, source.body_height if source.follow else source.scene_span)
        if root != self._camera_root:
            self._camera_root = root
            self.scene_center = source.scene_center.copy()
            if self.auto_fit:
                self.fit_view()
        self.update()

    def fit_view(self):
        # Unlike the editor's frame_all, this never probes loaders/character assets.
        self.pan[:] = 0
        aspect = max(.4, self.width() / max(1, self.height()))
        self.distance = max(1., getattr(self, '_review_span', 1.7)*.6/tan(radians(20))/min(1., aspect))
        self.auto_fit = True
        self.update()

    def frame_all(self):
        if self._source is not None:
            self.scene_center = self._source.scene_center.copy()
        self.fit_view()

    @contextmanager
    def _borrow(self):
        source = self._source
        defaults = {}
        for name in _BORROW:
            if hasattr(source, name):
                defaults[name] = (name in self.__dict__, self.__dict__.get(name))
                setattr(self, name, getattr(source, name))
        # draw helpers may cache hit-tests on a gizmo. Never hand them the editor's
        # gizmo, including while a user drags a handle in the primary camera.
        for name in ('object_edit', 'camera_edit', 'first_person_camera_edit'):
            obj = getattr(source, name)
            setattr(self, name, copy(obj) if obj is not None else None)
        try:
            yield
        finally:
            self.object_edit = self.camera_edit = self.first_person_camera_edit = None
            for name, (existed, value) in defaults.items():
                if existed:
                    setattr(self, name, value)
                else:
                    delattr(self, name)

    def paint_scene(self, event):
        source = self._source
        if source is None or self._received is None or _scene_key(source) != self._received[1]:
            painter = QPainter(self)
            painter.fillRect(self.rect(), self.palette().window())
            painter.drawText(self.rect(), Qt.AlignCenter, localized('Waiting for main view…','Ожидание основного вида…'))
            painter.end()
            return
        # Even if the main media clock has already advanced, render the last
        # *presented* frame, not the next clock sample with the old character draw.
        key = self._received[1]
        if self._asset_key != key:
            if self._asset_key is not None and OPENGL_VIEW and self.isValid():
                # Identically named actor/rig keys in two projects need not have
                # identical geometry. A fresh primary result is a cache boundary.
                self.cleanup_gl()
                self.makeCurrent()  # cleanup_gl restores/releases its own context
            self.face_manifests.clear()
            self.face_surfaces.clear()
            self.mesh_error = self.mesh_presented_index = self.bone_error = None
            self._asset_key = key
        with self._borrow():
            super().paint_scene(event)

    def retire(self):
        self._source = self._review_packet = self._received = None
        self._camera_update_timer.stop()
        self.hide()
        self.cleanup_gl()
        self.face_surfaces.clear()
        self.face_manifests.clear()
        # A quick Off/On can occur before DeferredDelete. Detach the hidden
        # widget now, or the splitter still sizes a third (retired) pane.
        self.setParent(None)
        self.deleteLater()


class SplitReview(QSplitter):
    def __init__(self, primary):
        super().__init__(Qt.Horizontal)
        self.primary = primary
        self.companion = None
        self.setChildrenCollapsible(False)
        self.addWidget(primary)

    def set_enabled(self, enabled):
        if bool(enabled) == (self.companion is not None):
            return
        if enabled:
            child = ReviewView(self.primary)
            self.companion = self.primary._review_peer = child
            self.addWidget(child)
            self.setStretchFactor(0, 1)
            self.setStretchFactor(1, 1)
            self.setSizes([max(1, self.width()//2)]*2)
            child.show()
            self.primary.update()
        else:
            child = self.companion
            self.companion = self.primary._review_peer = None
            child.retire()
