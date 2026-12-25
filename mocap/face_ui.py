"""Link the optional face worker to the ordinary offline processing queue."""
import json

from PySide6.QtCore import QSignalBlocker, Qt
from .face_data import FILE, face_options, manifest, root_for, saved_options

FACE_OPTION_BOXES = (('sensitive_detection', 'face_sensitive'), ('jaw_from_lips', 'face_jaw'),
                     ('steady_blinks', 'face_steady_blinks'))



def _causal_face_samples(samples):
    """Keep missing prefix at -1; after a real observation hold the last sample.

    Face export uses the same causal convention. Never replace a negative index
    with a future expression or allow NumPy to interpret it as the last frame.
    """
    import numpy as np
    hold = np.maximum.accumulate(np.where(samples >= 0, np.arange(len(samples)), -1))
    result = samples.copy()
    observed = hold >= 0
    result[observed] = samples[hold[observed]]
    return result


class FaceWorkspace:
    def face_project(self):
        if self.project is None:
            return None
        root = self.people_root if self.people_root is not None else root_for(self.project)
        return root if (root/'input.mp4').is_file() else None

    def face_job(self):
        root = self.face_project()
        if root is None:
            return None
        arguments = ['--project',str(root)]
        if self.people_state is not None:
            selected = self.checked_people()
            if not selected:
                return None
            for person in selected:
                arguments += ['--person',str(person['id'])]
        arguments += ['--face-options',json.dumps(self.selected_face_options())]
        return 'face_track',arguments

    def selected_face_options(self):
        return {key: getattr(self, name).isChecked() for key, name in FACE_OPTION_BOXES}

    def restore_face_options(self, options):
        options = face_options(options)
        for key, name in FACE_OPTION_BOXES:
            box = getattr(self, name)
            with QSignalBlocker(box):
                box.setChecked(options[key])

    def face_options_toggled(self, _checked=False):
        # The face job saves the options; it tracks again only if a capture option changed.
        if self.track_face.isChecked():
            self.track_face_toggled(True)

    def face_playback_archive(self, root):
        from .face_playback import FacePlayback

        if not hasattr(self, '_face_playback'):
            self._face_playback = FacePlayback(self)
            self._face_playback.changed.connect(self.face_playback_ready)
        return self._face_playback.request(root)

    def face_playback_ready(self):
        cache = self._face_playback
        if cache.closed:
            return
        if cache.error:
            self.log.append('Face playback unavailable: ' + cache.error)
        self._stream_frame = None
        self.update_face_overlay(refresh=True)

    def close_face_playback(self):
        if hasattr(self, '_face_playback'):
            self._face_playback.close()

    def neutral_face_person(self):
        item = self.people_list.currentItem()
        if item is not None and isinstance(item.data(Qt.UserRole), str):
            raise ValueError('Select a person in the People list, rather than a character.')
        person = self.current_person()
        if person is None or not isinstance(person.get('id'), int):
            raise ValueError('Select a person in the People list first.')
        return person

    def neutral_scope(self):
        scope = getattr(self, 'face_neutral_scope', None)
        return scope.currentData() if scope is not None else 'all'

    def update_neutral_face_controls(self, archive):
        if not hasattr(self, 'set_neutral_face'):
            return
        ready = archive is not None and not self.busy and not self.contact_saving
        try:
            person = self.neutral_face_person()
            ident = person['id']
            ready = ready and ident in archive.index
        except (ValueError, AttributeError):
            person, ident, ready = None, None, False
        frame = archive.neutral_frames.get(ident) if archive is not None else None
        name = person.get('name', 'Person ' + str(ident)) if person else 'Face'
        self.set_neutral_face.setEnabled(bool(ready))
        scopes = getattr(archive, 'regional_frames', {}).get(ident, {}) if archive is not None else {}
        scope = self.neutral_scope()
        self.reset_neutral_face.setEnabled(bool(ready and ((frame is not None or scopes) if scope == 'all' else scope in scopes)))
        from .language import localized
        label = localized('Neutral: Default', 'Нейтраль: по умолчанию') if frame is None else localized('Whole face', 'Всё лицо') + f': {frame+1}'
        for key, en, ru in (('lids', 'Eyelids', 'Веки'), ('mouth', 'Mouth and jaw', 'Рот и челюсть')):
            if key in scopes:
                label += ' | ' + localized(en, ru) + f': {scopes[key]+1}'
        self.neutral_face_note.setText(name + ' · ' + label)

    def set_current_neutral_face(self):
        if self.busy or self.contact_saving:
            return
        try:
            from .face_neutral import set_neutral
            root = self.face_project()
            archive = self.face_playback_archive(root)
            if archive is None:
                raise ValueError('Wait for the saved face tracking data to load, or run Track Face first.')
            person = self.neutral_face_person()
            project, frame = self.project, self.motion_view.index
            if self.people_state:
                if self.scene_data is None:
                    raise ValueError('Wait for the people scene to load.')
                current = self.scene_data.take_at(person['id'], self.motion_view.scene_time, self.project)
                if current is None:
                    raise ValueError('This person has no take at the current timeline position.')
                take, frame = current
                project = take.project
            slot, sample, source = archive.resolve(project, frame, person=person['id'])
            if sample < 0 or sample != source:
                raise ValueError('Choose a frame where this person’s face was tracked successfully, rather than a held expression.')
            self.stop_playback()
            set_neutral(archive, person['id'], int(source), region=self.neutral_scope())
            self._stream_frame = None
            self.update_face_overlay(refresh=True)
            self.status.setText(person.get('name', 'Person') + ' neutral face set at capture frame ' + str(source + 1) + '.')
        except (OSError, ValueError, KeyError, IndexError) as error:
            self.status.setText('Cannot set neutral face: ' + str(error))

    def reset_current_neutral_face(self):
        if self.busy or self.contact_saving:
            return
        try:
            from .face_neutral import reset_neutral
            root = self.face_project()
            if root is None:
                return
            person = self.neutral_face_person()
            reset_neutral(root, person['id'], region=self.neutral_scope())
            self._stream_frame = None
            self.update_face_overlay(refresh=True)
            self.status.setText(person.get('name', 'Person') + ' neutral face reset.')
        except (OSError, ValueError, KeyError) as error:
            self.status.setText('Cannot reset neutral face: ' + str(error))

    def update_face_overlay(self, refresh=False):
        enabled = self.track_face.isChecked()
        archive = None
        try:
            # Also let active streaming reuse this preparation when overlay is off.
            root = self.face_project()
            archive = self.face_playback_archive(root)
        except (OSError, ValueError, KeyError):
            root = None
        self.update_neutral_face_controls(archive)
        visible_archive = archive if enabled else None
        key = (root, id(visible_archive)) if enabled and root is not None else None
        if refresh or key != getattr(self, '_face_overlay_key', None):
            self._face_overlay_key = key
            self.motion_view.face_archive = visible_archive
            self.motion_view.face_surfaces.clear()
            self.motion_view.face_manifests.clear()
            self.motion_view.update()

    def _native_character_face_draw(self, take, data, frame):
        """One canonical source row drives both authored bones and raw shapes."""
        import numpy as np
        from pathlib import Path
        from collections import OrderedDict
        from .language import localized as L
        asset = data['asset']
        values = asset['face_native_values']
        native = asset['cc_native_preview']
        zero = np.zeros(values.shape[1], dtype=np.float32)
        row = values[frame] if 0 <= frame < len(values) else zero
        if not self.track_face.isChecked() or take is None:
            row = zero
        elif take.get('source'):
            path = Path(take['source'])
            cache = getattr(self, '_face_playback', None)
            archive = cache.archive if cache is not None and not cache.closed else None
            if cache is not None and not cache.closed:
                memos = getattr(self, '_character_face_memos', None)
                if memos is None:
                    memos = self._character_face_memos = OrderedDict()
                identity = (asset.get('key'), id(asset))
                memo = memos.setdefault(identity, {})
                memos.move_to_end(identity)
                while len(memos) > 16:
                    memos.popitem(last=False)
                # Reuse the same source-time and hold mapping as FBX export.
                key = (str(path), id(cache), cache.generation, id(archive))
                selection = memo.get('_native_live_selection')
                if selection is None or selection[0] != key:
                    selection = (key, 'saved', None, None)
                    try:
                        state = manifest(path)
                        root = Path(root_for(path, state)).resolve()
                        cache_key = getattr(cache, 'key', None)
                        pending = cache_key is not None and Path(cache_key[0]).resolve()==root
                        if archive is None:
                            # While recapture/calibration loads, do not flash
                            # the old pose (or mixed saved/live modes).
                            if pending or (root/FILE).is_file():
                                selection = (key, 'neutral', None, None)
                        elif root==archive.root:
                            selection = (key, 'neutral', None, None)
                            if tuple(archive.channels)!=asset['face_native_channels'] or int(state['frames'])!=len(values):
                                raise ValueError('Native source frame/channel binding changed.')
                            slot = archive.index.get(state.get('person_id',1))
                            if slot is not None:
                                indices=np.rint((float(state['start'])+np.arange(len(values))/float(state['fps'])
                                                 -float(archive.info['start']))*float(archive.info['fps'])).astype(np.int64)
                                samples=np.full(len(indices),-1,dtype=np.int64)
                                valid=(indices>=0)&(indices<archive.held.shape[1])
                                samples[valid]=archive.held[slot,indices[valid]]
                                if np.any(samples>=0):
                                    samples=_causal_face_samples(samples)
                                    selection=(key,'live',slot,samples)
                    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                        # Saved portable take remains usable if source unavailable;
                        # invalid current live binding is neutral as a unit.
                        if archive is not None and selection[1]=='neutral':
                            self.log.append(L('Native CC face: live binding needs retarget: ',
                                'Нативная мимика CC: требуется повторный ретаргет: ')+str(error))
                    memo['_native_live_selection'] = selection
                _, mode, slot, samples = selection
                if mode=='neutral':
                    row=zero
                elif mode=='live' and 0<=frame<len(samples):
                    sample=samples[frame]
                    row=zero if sample<0 else np.asarray(np.clip(archive.values[slot,sample],0.,1.),dtype=np.float32)
        # This is a one-row broadcast, not a second full animation/geometry.
        shapes = row[list(native['morph_ids'])]
        return dict(data, asset=dict(asset, face_weights=np.broadcast_to(shapes,asset['face_weights'].shape)),
                    native_face_row=row)

    def character_face_draw(self, character, take, data, frame):
        """Resolve live CC/ARKit morph coefficients against a stable captured take.

        The preview worker owns immutable geometry and baked weights; the UI
        only selects a per-frame row. An older preview can get a live binding
        if its original track exactly matches the current capture and profile.
        """
        import numpy as np
        from pathlib import Path
        from .language import localized as L

        asset = data['asset']
        if 'cc_native_preview' in asset:
            return self._native_character_face_draw(take,data,frame)
        baked = asset.get('face_weights')
        if baked is not None and not 0 <= frame < len(baked):
            return data
        def draw_row(row):
            # Zero-stride view of one row, not another full animation array.
            # The GL renderer uploads only the selected frame.
            return dict(data, asset=dict(asset, face_weights=np.broadcast_to(
                np.asarray(row, dtype=np.float32), baked.shape)))

        if not self.track_face.isChecked():
            return data if baked is None else draw_row(np.zeros(baked.shape[1], dtype=np.float32))
        if not take.get('source'):
            return data
        path = Path(take['source'])
        cache = getattr(self, '_face_playback', None)
        archive = cache.archive if cache is not None and not cache.closed else None
        # The asynchronous archive changes on capture, smoothing and neutral
        # edits. No expensive file I/O / resmoothing occurs on each paint.
        if archive is None:
            return data
        from collections import OrderedDict
        memos = getattr(self, '_character_face_memos', None)
        if memos is None:
            memos = self._character_face_memos = OrderedDict()
        identity = (asset.get('key'), id(asset))
        memo = memos.setdefault(identity, {})
        memos.move_to_end(identity)
        while len(memos) > 16:
            memos.popitem(last=False)
        key = (str(path), id(cache), cache.generation, id(archive))
        selection = memo.get('_face_live_selection')
        if selection is None or selection[0] != key:
            # Cache unsuccessful or unrelated lookups until the archive changes.
            # A render loop must never repeatedly open project/rig manifests.
            memo['_face_live_selection'] = (key, None, None, None)
            try:
                state = manifest(path)
                if Path(root_for(path, state)).resolve() != archive.root:
                    return data
                rig = memo.get('_face_preview_rig')
                if rig is None:
                    # Some old targets need one explicit reimport to add CC's
                    # authored jaw/eye geometry. Only announce for known CC4
                    # Standard/Extended; ordinary Mixamo/UE are not warnings.
                    from .face_rig import auto_profile, cc_profile_kind
                    record = Path(asset['key'])
                    info = json.loads((record/'import.json').read_text(encoding='utf8'))
                    kind = info['kind']
                    if kind == 'pmx':
                        return data
                    rig = json.loads((record/(kind+'-rig.json')).read_text(encoding='utf8'))
                    memo['_face_preview_rig'] = rig
                    morphs = rig.get('face_morphs', ())
                    cc = cc_profile_kind(morphs)
                    authored = rig.get('cc_expression_bake')
                    if cc in ('standard', 'extended') and (
                            not isinstance(authored, dict) or authored.get('status') != 'applied'):
                        self.log.append(L('CC4 preview: for full authored jaw and eye shapes, reimport the original FBX with its matching CC Expression JSON beside it. Your existing rig is unchanged.',
                                          'CC4: для полных авторских движений челюсти и глаз заново импортируйте исходный FBX с его CC Expression JSON рядом. Текущий риг не изменён.'))
                    if baked is None and auto_profile(morphs)['bindings']:
                        self.log.append(L('Face preview geometry is not present in this old take. Retarget this character once to enable live expressions without rebaking the body on every face edit.',
                                          'В старом дубле отсутствует геометрия мимики. Один раз повторите ретаргет персонажа; следующие правки лица будут обновляться без пересчёта тела.'))
                if baked is None:
                    return data
                if int(state['frames']) != len(baked):
                    raise ValueError('Face and body frame counts differ.')
                slot = archive.index.get(state.get('person_id', 1))
                if slot is None:
                    raise ValueError('No face archive for this character.')
                # Same nearest-timestamp and missing-frame convention as the
                # FBX export: leading missing frames stay neutral; then hold.
                indices = np.rint((float(state['start']) + np.arange(len(baked))
                                   / float(state['fps']) - float(archive.info['start']))
                                  * float(archive.info['fps'])).astype(np.int64)
                samples = np.full(len(indices), -1, dtype=np.int64)
                valid = (indices >= 0) & (indices < archive.held.shape[1])
                samples[valid] = archive.held[slot, indices[valid]]
                good = np.flatnonzero(samples >= 0)
                if not len(good):
                    # An available matching live source with no actual face
                    # must not show a stale saved expression. Keep portable
                    # saved playback when the live source itself is missing.
                    memo['_face_live_selection'] = (key, 'neutral', None, None)
                    return draw_row(np.zeros(baked.shape[1], dtype=np.float32))
                samples = _causal_face_samples(samples)
                mapping = memo.get('_face_live_binding')
                if mapping is None:
                    saved = asset.get('face_source_channels')
                    if saved is not None:
                        mapping = tuple(saved.tolist())
                    else:
                        # Old shape geometry has no explicit source binding.
                        # Confirm the existing profile against the complete,
                        # actually baked capture before allowing live edits.
                        # Do not silently substitute guessed custom mappings.
                        from .face_rig import auto_profile, cc_profile_kind
                        morphs = rig.get('face_morphs', ())
                        if cc_profile_kind(morphs):
                            mapping = tuple(b['channel'] for b in auto_profile(morphs)['bindings']
                                            if b['channel'] in archive.channels)
                        elif baked.shape[1] == len(archive.channels):
                            mapping = tuple(archive.channels)
                        else:
                            raise ValueError('Legacy facial binding is unavailable.')
                        ids = [archive.channels.index(n) for n in mapping]
                        if len(ids) != baked.shape[1]:
                            raise ValueError('Legacy facial binding changed.')
                        # Check in bounded chunks (long clips need no full
                        # duplicate array). Exact equality is intentional.
                        # A previous release baked the first future observed
                        # expression into the missing prefix. Accept that exact
                        # historical representation only after verifying every
                        # observed/held row; modern neutral prefixes are valid
                        # too. Never accept arbitrary mismatched legacy shapes.
                        neutral_prefix = legacy_prefix = True
                        first_row = np.clip(archive.values[slot, samples[good[0]], ids], 0., 1.)
                        for first in range(0, len(baked), 512):
                            last = min(len(baked), first + 512)
                            positions = samples[first:last]
                            present = positions >= 0
                            actual = baked[first:last]
                            if np.any(present):
                                expected = np.clip(archive.values[slot, positions[present]][:, ids], 0., 1.)
                                if not np.array_equal(expected, actual[present]):
                                    raise ValueError('Legacy facial binding cannot be verified against this capture.')
                            if np.any(~present):
                                prefix = actual[~present]
                                neutral_prefix &= not bool(np.any(prefix))
                                legacy_prefix &= bool(np.all(prefix == first_row))
                                if not (neutral_prefix or legacy_prefix):
                                    raise ValueError('Legacy facial binding cannot be verified against this capture.')
                        # Keep this proof across a reopened project. Do not edit
                        # the existing NPZ, its rig or any saved animation.
                        from .retarget.face_preview import save_legacy_binding
                        try:
                            save_legacy_binding(Path(asset['key']), mapping)
                        except OSError:
                            # A read-only project can still use the in-memory map.
                            pass
                    memo['_face_live_binding'] = mapping
                ids = tuple(archive.channels.index(n) for n in mapping)
                if len(ids) != baked.shape[1]:
                    raise ValueError('Facial binding changed.')
                selection = (key, slot, samples, ids)
                memo['_face_live_selection'] = selection
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                # A legacy cache is preserved. Request an explicit retarget only
                # when the binding cannot be verified; do not overwrite a rig.
                warning = (str(path), asset.get('key'), cache.generation)
                if memo.get('_face_live_warning') != warning:
                    memo['_face_live_warning'] = warning
                    self.log.append(L('Face preview retains its saved expressions. Retarget this character to refresh the face binding: ',
                                      'Предпросмотр сохраняет записанную мимику. Повторите ретаргет персонажа, чтобы обновить соответствие лица: ') + str(error))
                return data
        _, slot, samples, ids = selection
        if slot == 'neutral':
            return draw_row(np.zeros(baked.shape[1], dtype=np.float32))
        if slot is None:
            return data
        sample = samples[frame]
        if sample < 0:
            return draw_row(np.zeros(baked.shape[1], dtype=np.float32))
        return draw_row(np.clip(archive.values[slot, sample, list(ids)], 0., 1.))

    def restore_track_face(self, enabled):
        with QSignalBlocker(self.track_face):
            self.track_face.setChecked(enabled is True)
        self.restore_face_options(self.saved_face_options())
        self.update_face_overlay()

    def saved_face_options(self):
        # The options of the saved capture; a project without one starts from the defaults.
        root = self.face_project()
        try:
            state = manifest(root) if root is not None else {}
        except (OSError, ValueError):
            state = {}
        if root is not None and ('face_options' in state or (root/FILE).is_file()):
            return saved_options(root, state)
        defaults = self.default_groups()
        return defaults and defaults['face_options']

    def track_face_toggled(self, enabled):
        self.update_face_overlay(refresh=True)
        if enabled and not self.busy and not self.contact_saving:
            try:
                job=self.face_job()
                if job is not None:
                    self.start_jobs([job])
            except (OSError,ValueError) as error:
                self.status.setText('Face tracking unavailable: '+str(error))

    def queue_face_after_reconstruction(self):
        if self.model_choice.currentData()=='vidihand2':
            return
        if (self.jobs or self.failed or self.cancelled or not self.track_face.isChecked()
                or not self._batch_has_motion or self.current_stage not in
                ('export','flow_export','gemx_reconstruct','mamma_publish','prompthmr_publish')):
            return
        try:
            job=self.face_job()
            if job is not None:
                self.jobs.append(job)
        except (OSError,ValueError) as error:
            self.log.append('Face tracking unavailable: '+str(error))
