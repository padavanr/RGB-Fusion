"""Imported targets are distinct from source people and extraction selections."""
from .language import localized, tr
import json,os,sys,time,uuid,shutil,codecs,math
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt,QProcess,QTimer,QProcessEnvironment
from PySide6.QtWidgets import QFileDialog,QListWidgetItem,QMenu,QMessageBox
from .paths import ROOT,HOME
from .storage import atomic_json
from .character_data import CharacterLoader
from .fusion_experimental import enabled

def native_cc_candidate(filename):
    """Offer the experimental route only for an apparent original CC4 export.

    This is a UI hint; the import worker independently validates the exact FBX,
    sidecar, raw geometry, skin and authored bone offsets before creating assets.
    """
    from .retarget.cc_jaw_morphs import MAX_JSON, _unique_pairs, _bad_constant
    try:
        f=Path(filename); sidecar=f.with_suffix('.json')
        if (f.suffix.lower()!='.fbx' or not sidecar.is_file() or sidecar.is_symlink()
                or sidecar.resolve().parent!=f.resolve().parent):
            return False
        with sidecar.open('rb') as stream:
            raw=stream.read(MAX_JSON+1)
        if len(raw)>MAX_JSON:
            return False
        unit=json.loads(raw.decode('utf-8-sig'),object_pairs_hook=_unique_pairs,parse_constant=_bad_constant)
        entry=unit[f.stem]['Object'][f.stem]
        return (entry['Generation']=='RL_CC3_Plus' and entry['ExpressionSet'] in ('3','4')
                and isinstance(entry['Expression'],dict) and isinstance(entry['Meshes'],dict))
    except (OSError,ValueError,TypeError,KeyError,RecursionError):
        return False


class CharacterWorkspace:
    def init_characters(self):
        self.character_root=None;self.characters=[];self.character_assets={};self.character_process=None
        self._character_index_unreadable=False
        self.character_refresh_queue=[];self.character_refresh_total=0
        self.character_session=HOME/'character_scenes'/uuid.uuid4().hex
        self._capture_characters=None
        self._retarget_after_face=None
        self._character_for_scene=None
        self.character_loader=CharacterLoader(self)
        self.character_loader.ready.connect(self.character_ready)
        self.character_loader.evicted.connect(lambda key:self.character_assets.pop(key,None))
        self.character_loader.changed.connect(self.motion_view.update)
        self.character_loader.failed.connect(lambda key,msg:self.status.setText('Character preview: '+msg))
        self.character_loader.preparing.connect(lambda msg:self.status.setText(msg) if self.character_process is None else None)
        self.character_loader.start()
        self.character_timer=QTimer(self);self.character_timer.setInterval(500)
        self.character_timer.timeout.connect(self.character_progress)
        self.people_list.characterMenuRequested.connect(self.character_menu)
        self.motion_view.character_workspace=self

    def sync_characters(self):
        root=Path(self.workspace_root or self.project or self.character_session)
        if root!=self.character_root:
            self._character_for_scene=None
            blocked=self.people_list.blockSignals(True)
            for i in range(self.people_list.count()-1,-1,-1):
                if isinstance(self.people_list.item(i).data(Qt.UserRole),str):self.people_list.takeItem(i)
            self.people_list.blockSignals(blocked)
            self.character_loader.reset();self.character_assets.clear();self.motion_view.clear_characters()
            self.character_root=root;self.characters=[]
            self._character_index_unreadable=False
            self.solo_mannequin.setChecked(False)
            p=root/'characters/index.json'
            try:
                data=json.loads(p.read_text(encoding='utf8'))
                if not isinstance(data,list):raise ValueError('Invalid character list.')
                if len(data)>8:raise ValueError('Too many imported characters (maximum 8).')
                for c in data:
                    if not isinstance(c,dict) or not all(isinstance(c.get(k),str) for k in ('id','name','kind','asset')):
                        raise ValueError('Invalid character list entry.')
                    self.character_path(c['asset'])
                    if c.get('animation'):
                        self.character_path(c['animation'])
                        for take in c.get('takes',[]):self.character_path(c['animation']+'/'+take['folder'])
                self.characters=data
                self.solo_mannequin.setChecked(any(c.get("preset") for c in data))
            except FileNotFoundError:
                pass
            except (ValueError,OSError,KeyError,TypeError) as exc:
                self._character_index_unreadable=True
                self.status.setText('Cannot load characters: '+str(exc))
            for c in self.characters:self.request_character(c)
        self.append_character_rows()

    def capture_characters(self):
        """Snapshot asset references before opening a fresh clip or Fusion workspace."""
        selected=self.selected_character()
        if selected and not selected.get('visible',True):
            selected=None
        if self.character_root==self.character_session:
            # Keep the entire unsaved library, but animate only the selected row.
            rows=[{k:v for k,v in c.items() if k!='clips'} for c in self.characters]
        elif selected:
            # Copy the asset only. Its old takes and source belong to another project.
            selected={key:selected[key] for key in ('name','kind','asset','preset') if key in selected}
            selected.update(id=uuid.uuid4().hex,visible=True)
            rows=[selected]
        else:
            return None
        if rows:
            return dict(source=str(self.character_root/'characters'),characters=rows,
                        selected=selected['id'] if selected else None)

    def adopt_characters(self, selection, *, retarget=False, capture_face=False):
        """Only a successful new capture or blank session can receive these copies."""
        if (not selection or self.busy or self.characters or self._character_index_unreadable
                or (self.character_root/'characters/index.json').exists()
                or Path(selection['source'])==self.character_root/'characters'):
            return False
        folder='import-'+uuid.uuid4().hex
        self.start_character_job(dict(mode='adopt',prefix=folder,**selection,
            output=str(self.character_path(folder)),auto_retarget=retarget,capture_face=capture_face))
        return True

    def retarget_capture(self, ident):
        """Wait for shared placements, and never pick a person from a group implicitly."""
        if self.busy or self.contact_saving or self.failed or self.cancelled:
            return
        target=next((c for c in self.characters if c['id']==ident and c.get('visible',True) and not c.get('takes')),None)
        if not target:
            return
        if self.people_state:
            if len(self.checked_people())!=1:
                self.status.setText(localized('Right-click the character and choose Retarget to select an actor.',
                                               'Щёлкните по персонажу правой кнопкой и выберите актёра для переноса.'))
                return
            if self.scene_data is None:
                if self._scene_key is not None:
                    self._character_for_scene=(self.scene_loader.generation,ident)
                return
        try:
            sources=self.character_sources(checked_only=True)
        except (OSError,ValueError,TypeError,KeyError) as error:
            self.status.setText(localized('Cannot load source motion: ', 'Не удалось прочитать анимацию: ')+str(error))
            return
        if len(sources)==1:
            self.retarget_character(target,sources[0],focus_after=True)
        else:
            self.status.setText(localized('No unique prepared motion. Right-click the character to choose a source.',
                                           'Укажите источник движения через контекстное меню персонажа.'))

    def character_path(self,relative):
        base=(self.character_root/'characters').resolve();p=(base/relative).resolve()
        if not p.is_relative_to(base):raise ValueError('Invalid character project path')
        return p

    def save_characters(self, characters):
        path=self.character_root/'characters/index.json'
        try:
            if self._character_index_unreadable:
                backup=path.with_name(f'index.unreadable-{uuid.uuid4().hex}.json')
                created=False
                try:
                    with path.open('rb') as source, backup.open('xb') as output:
                        created=True
                        shutil.copyfileobj(source,output)
                        output.flush()
                        os.fsync(output.fileno())
                except OSError:
                    if created:backup.unlink(missing_ok=True)
                    raise
                self.log.append('Unreadable character index backed up to '+str(backup))
            atomic_json(path,characters)
        except OSError as exc:
            message='Cannot save characters: '+str(exc)
            self.status.setText(message);self.log.append(message)
            return False
        self._character_index_unreadable=False
        self.characters=characters
        return True

    def selected_character(self):
        item=self.people_list.currentItem()
        key=item.data(Qt.UserRole) if item else None
        return next((c for c in getattr(self,'characters',[]) if key=='character:'+c['id']),None)

    def export_character(self,c,*,quick=False):
        if not c.get('takes') or self.busy:return
        if c.get('needs_retarget'):
            self.status.setText('Character motion is out of date. Apply Correction or retarget it again.');return
        from .person_names import export_stem
        from .character_export_dialog import CharacterExportDialog,has_prop
        animation=self.character_path(c['animation'])
        folder=animation/c['takes'][0]['folder']
        props=enabled(self) and c['kind']=='mixamo' and any(has_prop(animation/t['folder']) for t in c['takes'])
        dialog=CharacterExportDialog(c['kind'],self,take_folder=folder,prop_available=props)
        if quick and not props and not dialog.face_export.checkbox.isChecked():
            dialog.reset_defaults()
            accepted=True
        else:
            accepted=dialog.exec()
        options=dialog.options();dialog.deleteLater()
        if not accepted:return
        extension=options['format'];label=extension.upper()
        stem=export_stem(c['name']);takes=c['takes']
        if len(takes)==1:
            name,_=QFileDialog.getSaveFileName(self,localized('Export Character', 'Экспорт персонажа'),stem+'.'+extension,f'{label} (*.{extension})')
            if not name:return
            if Path(name).suffix.lower()!='.'+extension:
                name+='.'+extension
                if Path(name).exists() and QMessageBox.question(self,localized('Export Character', 'Экспорт персонажа'),localized('Replace the existing file?', 'Заменить существующий файл?'))!=QMessageBox.Yes:return
            files=[name]
        else:
            name=QFileDialog.getExistingDirectory(self,localized('Export Character Takes', 'Экспорт дублей персонажа'))
            if not name:return
            files=[str(Path(name)/(stem+f'_take_{i+1}.{extension}')) for i in range(len(takes))]
            if any(Path(p).exists() for p in files) and QMessageBox.question(self,localized('Export Character', 'Экспорт персонажа'),localized('Replace existing files with these names?', 'Заменить существующие файлы с такими именами?'))!=QMessageBox.Yes:return
        self.start_character_job(dict(mode='export',output=str(self.character_path('export-'+uuid.uuid4().hex)),
            animation=str(self.character_path(c['animation'])),takes=takes,files=files,source_name=c['name'],**options))

    def append_character_rows(self):
        if not hasattr(self,'characters'):return
        blocked=self.people_list.blockSignals(True)
        try:
            existing={self.people_list.item(i).data(Qt.UserRole):self.people_list.item(i) for i in range(self.people_list.count())}
            for c in self.characters:
                key='character:'+c['id'];item=existing.get(key)
                if item is None:
                    item=QListWidgetItem();item.setData(Qt.UserRole,key);item.setData(Qt.UserRole+1,'#69c9b8')
                    item.setFlags(item.flags()|Qt.ItemIsUserCheckable);self.people_list.addItem(item)
                item.setText(c['name']+(' · Needs retarget' if c.get('needs_retarget') else ''));item.setCheckState(Qt.Checked if c.get('visible',True) else Qt.Unchecked)
                item.setToolTip('Character · '+(c['name'] if c.get('preset') else c['kind'].upper())+'\nRight-click > Retarget to choose a source person. Check to show; uncheck to hide.\n'+
                    (('Baked from '+c.get('source_name','source')+' ('+c.get('result','')+'). Apply Correction also updates linked characters. Retarget again after replacing source motion.') if c.get('takes') else 'Rest pose. No motion assigned.'))
        finally:self.people_list.blockSignals(blocked)
        self.append_object_rows()

    def character_checked(self,item):
        key=item.data(Qt.UserRole)
        if not isinstance(key,str) or not key.startswith('character:'):return False
        ident=key.split(':',1)[1]
        characters=[dict(c,visible=item.checkState()==Qt.Checked) if c['id']==ident else c
                    for c in self.characters]
        if not self.save_characters(characters):self.append_character_rows()
        self.update_readiness()
        self.motion_view.update();return True

    def easy_character(self):
        if self.busy or self.contact_saving:return
        self.sync_characters()
        if self.busy:return
        if len(self.characters)>=8:
            QMessageBox.information(self,'Easy Mode',localized('Maximum 8 characters.', 'В проекте может быть не более восьми персонажей.'));return
        name,_=QFileDialog.getOpenFileName(self,localized('Easy Mode · Skinned FBX','Выберите FBX с мешем, привязанным к скелету'),'','FBX (*.fbx)')
        if not name:return
        ident=uuid.uuid4().hex
        self.start_character_job(dict(mode='inspect_fbx',file=name,output=str(self.character_path(ident+'/scan')),id=ident))

    def choose_character(self):
        # One file selection; exact original CC4 + matching sidecar gets the
        # real jaw/eye bones automatically. Only the Blender worker can decide.
        self._choose_character(face_mode='auto')

    def choose_native_character(self):
        """One-shot explicit native request; fail clearly instead of fallback."""
        self._choose_character(face_mode='native')

    def choose_shape_character(self):
        """One-shot compatibility import for custom face mapping."""
        self._choose_character(face_mode='shapes')

    def _choose_character(self, *, face_mode):
        if self.busy or self.contact_saving:return
        self.sync_characters()
        if self.busy:return
        if len(self.characters)>=8:
            QMessageBox.information(self,localized('Import Character','Импорт персонажа'),
                localized('Up to 8 characters are supported per project.','До 8 персонажей на проект.'));return
        if face_mode not in ('auto','native','shapes'):raise ValueError('Invalid face import mode')
        title={
            'auto': localized('Import Character','Импорт персонажа'),
            'native': localized('Native CC4 face','Нативная мимика CC4'),
            'shapes': localized('CC4 shape-only compatibility','CC4: совместимые шейпы')
        }[face_mode]
        name,_=QFileDialog.getOpenFileName(self,title,'','Humanoid characters (*.fbx *.vrm *.pmx)' if face_mode=='auto' else 'FBX (*.fbx)')
        if not name or self.busy or self.contact_saving:return
        candidate=native_cc_candidate(name)
        if face_mode=='native' and not candidate:
            self.status.setText(localized(
                'Native CC4 needs an original FBX and its matching Expression JSON. Use ordinary Import Character instead.',
                'Для нативной мимики нужен исходный FBX CC4 и соответствующий Expression JSON. Используйте обычный импорт персонажа.'))
            return
        request = ({'cc_native_face':True} if face_mode=='native' else
                   {'cc_auto_native':True} if face_mode=='auto' and candidate else {})
        ident=uuid.uuid4().hex
        self.start_character_job(dict(mode='import',file=name,output=str(self.character_path(ident+'/asset')),id=ident,**request))

    def character_sources(self, *, checked_only=False):
        from .motion_tools import result_is_current
        from .gemx_result import RECEIPT, is_project
        from .people_store import safe_child
        if self.people_state:
            if self.scene_data is None:return []
            people=self.checked_people() if checked_only else self.people_state['people']
        elif self.project:people=[dict(id=1,name=(self._single_actor or {}).get('name','Person 1'),takes=[dict(project=str(self.project),start=self.source_offset)])]
        else:people=[]
        result=[]
        for p in people:
            takes=[]
            for t in p.get('takes',[]):
                path=safe_child(self.people_root,t['project']) if self.people_state else Path(t['project'])
                metadata=path/(RECEIPT if is_project(path) else self.active_result+'_mixamo.json')
                if not metadata.is_file() or not result_is_current(path,self.active_result):continue
                manifest=json.loads((path/'project.json').read_text(encoding='utf8'))
                start=float(manifest.get('start',0.))
                # Preview scene's stored camera transform is the authoritative shared world.
                transform=None
                if self.scene_data:
                    st=self.scene_data.by_project.get(path.resolve())
                    if st is not None:transform=st.base_transform.tolist()
                takes.append(dict(project=str(path),start=start,transform=transform))
            if takes:result.append(dict(name=p['name'],takes=sorted(takes,key=lambda t:t['start'])))
        return result

    def character_menu(self,ident,position):
        if self.busy:return
        c=next((c for c in self.characters if 'character:'+c['id']==ident),None)
        if c is None:return
        menu=QMenu(self);retarget=menu.addMenu('Retarget')
        sources=self.character_sources()
        if not sources:retarget.addAction('No prepared source motion').setEnabled(False)
        for source in sources:
            action=retarget.addAction(source['name'])
            action.triggered.connect(lambda checked=False,s=source:self.retarget_character(c,s))
        export=menu.addAction(tr('Export Character...'));export.setEnabled(bool(c.get('takes')) and not c.get('needs_retarget'))
        export.triggered.connect(lambda:self.export_character(c))
        if enabled(self) and c['kind']=='mixamo' and hasattr(self,'fusion_props'):
            from .prop_capture import open_props
            props=menu.addAction(localized('Props…','Реквизит…'),lambda:open_props(self,c))
            props.setEnabled(bool(c.get('takes')) and not c.get('needs_retarget') and not self.contact_saving)
        menu.addSeparator()
        remove=menu.addAction('Remove Character')
        try:
            if menu.exec(position)==remove:self.remove_character(c['id'])
        finally:menu.deleteLater()

    def remove_character(self,ident):
        if self.busy:return
        remaining=[c for c in self.characters if c['id']!=ident]
        if len(remaining)==len(self.characters):return
        # Commit before changing the UI; a failed save must leave the row usable.
        if not self.save_characters(remaining):return
        blocked=self.people_list.blockSignals(True)
        try:
            key='character:'+ident
            current=self.people_list.currentItem()
            selected=current is not None and current.data(Qt.UserRole)==key
            # takeItem changes the current row synchronously. Without blocking,
            # person_selected can reload/clear this same list inside Qt's removal,
            # deleting the item while Qt still uses it (native access violation).
            for row in range(self.people_list.count()-1,-1,-1):
                if self.people_list.item(row).data(Qt.UserRole)==key:
                    self.people_list.takeItem(row)
            if selected:
                active=getattr(self,'active_person_id',None)
                items=[self.people_list.item(i) for i in range(self.people_list.count())]
                fallback=next((item for item in items if item.data(Qt.UserRole)==active),None)
                if fallback is None:
                    fallback=next((item for item in items if isinstance(item.data(Qt.UserRole),str)),None)
                self.people_list.setCurrentItem(fallback)
        finally:self.people_list.blockSignals(blocked)
        # Selection restoration is display-only: keep the source, frame and camera.
        self.update_readiness()
        self.motion_view.update()

    def retarget_character(self,c,source,*,focus_after=False):
        if self.busy or self.contact_saving:return
        if self.active_result.startswith('corrected_') and self.current_export() is None:
            self.status.setText('Apply contact changes before retargeting.');return
        folder=c['id']+'/animation-'+uuid.uuid4().hex
        job=dict(mode='retarget',output=str(self.character_path(folder)),asset=str(self.character_path(c['asset'])),id=c['id'],
                 animation=folder,result=self.active_result,source_name=source['name'],takes=source['takes'],
                 focus_after=focus_after)
        self.start_character_job(job)

    def prepare_character_refresh(self,jobs, camera_changed=False):
        from .retarget.refresh import correction_refreshes
        self.character_refresh_queue=correction_refreshes(self.characters,jobs,self.project,camera_changed=camera_changed)
        self.character_refresh_total=len(self.character_refresh_queue)
        ids={p['id'] for p in self.character_refresh_queue}
        if ids:
            characters=[dict(c,needs_retarget=True) if c['id'] in ids else c for c in self.characters]
            if not self.save_characters(characters):raise OSError(self.status.text())
            self.append_character_rows()

    def next_character_refresh(self):
        if not self.character_refresh_queue:return
        plan=self.character_refresh_queue.pop(0)
        c=next(c for c in self.characters if c['id']==plan['id'])
        folder=c['id']+'/animation-'+uuid.uuid4().hex
        job=dict(plan,mode='retarget',output=str(self.character_path(folder)),
                 asset=str(self.character_path(c['asset'])),animation=folder,
                 refresh_label=f"Updating {c['name']} · {self.character_refresh_total-len(self.character_refresh_queue)}/{self.character_refresh_total}")
        self.start_character_job(job)

    def start_character_job(self,job):
        self._character_for_scene=None
        from .retarget.runtime import blender
        from .runtime_registry import command
        try:
            if job['mode']!='adopt':blender()
            if job['mode'] in ('retarget','export','export_group'):
                job=dict(job,experimental_postprocessing=enabled(self))
            if job['mode']=='retarget':
                from .retarget.layer_profile import keep_layers
                takes=keep_layers(self,job['id'],job['takes'])
                if job['experimental_postprocessing']:
                    from .handle_grip import assign
                    takes=assign(self,takes,capture=True)
                job=dict(job, preview_face=True, takes=takes)
            path=self.character_root/'characters'/('job-'+uuid.uuid4().hex+'.json');atomic_json(path,job)
            args=['--request',str(path)]
            if job['mode']=='retarget':
                from .gemx_result import is_project
                if not is_project(job['takes'][0]['project']):
                    args+=['--project',job['takes'][0]['project']]
            cmd=command(ROOT,'character',args,frozen=getattr(sys,'frozen',False))
        except Exception as exc:
            self.character_refresh_queue=[]
            self.status.setText(str(exc));return
        self.stop_playback();self.character_job=job;self.character_started=time.monotonic();self.character_line='Starting character processing...';self.character_buffer='';self.character_cancelled=False
        self._character_decoder=codecs.getincrementaldecoder("utf-8")("replace");self._character_pending=""
        p=QProcess(self);self.character_process=p
        env=QProcessEnvironment.systemEnvironment();env.insert('PYTHONUTF8','1');env.insert('PYTHONIOENCODING','utf-8');p.setProcessEnvironment(env)
        p.setWorkingDirectory(str(ROOT));p.setProcessChannelMode(QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(self.character_output)
        p.finished.connect(self.character_finished)
        p.errorOccurred.connect(lambda error:self.character_finished(-1) if error==QProcess.FailedToStart else None)
        self.busy=True;self.progress.setRange(0,0);self.character_timer.start();self.character_progress();self.update_readiness()
        p.start(cmd[0],cmd[1:])

    def character_output(self, final=False):
        if not self.character_process:return
        text=self._character_decoder.decode(bytes(self.character_process.readAllStandardOutput()),final=final)
        self.character_buffer=(self.character_buffer+text)[-16000:]
        self._character_pending=(self._character_pending+text)[-16000:]
        lines=self._character_pending.split("\n");self._character_pending=lines.pop()
        if final and self._character_pending:lines.append(self._character_pending);self._character_pending=""
        for line in lines:
            if line.startswith('CHARACTER:'):
                self.character_line=line.partition(':')[2].strip()
                self.log.status_terminal(line.strip())
        self.character_progress()

    def character_progress(self):
        label=self.character_job.get('refresh_label')
        self.status.setText((label+' · ' if label else '')+self.character_line)
        self.task_info.setText(f'Character · {time.monotonic()-self.character_started:.0f}s elapsed')

    def _read_character_completion(self,complete,job):
        # A process can exit successfully with an incomplete/corrupt receipt.
        # Validate before saving characters or adopting any output.
        result=json.loads(complete.read_text(encoding='utf8'))
        if not isinstance(result,dict):
            raise ValueError('Invalid character completion receipt.')
        seconds=result.get('seconds')
        if type(seconds) not in (int,float) or not math.isfinite(seconds) or seconds<0:
            raise ValueError('Invalid character completion duration.')
        mode=job['mode']
        if mode=='adopt':
            rows=result.get('characters')
            if not isinstance(rows,list) or any(
                    not isinstance(c,dict)
                    or not all(isinstance(c.get(k),str) and c[k] for k in ('id','name','kind','asset'))
                    for c in rows):
                raise ValueError('Invalid adopted character list.')
            ids=[c['id'] for c in rows]
            if len(set(ids))!=len(ids) or set(ids)&{c['id'] for c in self.characters}:
                raise ValueError('Duplicate adopted character identifier.')
            if job.get('selected') and job['selected'] not in ids:
                raise ValueError('Selected character is missing from the completion receipt.')
            for c in rows:self.character_path(c['asset'])
        elif mode=='import':
            if not isinstance(result.get('kind'),str) or not result['kind']:
                raise ValueError('Missing imported character kind.')
            for key in ('cc_native_face','cc_expression_bake'):
                if key in result and not isinstance(result[key],dict):
                    raise ValueError('Invalid CC import receipt.')
        elif mode=='inspect_fbx':
            if not isinstance(result.get('parents'),dict):
                raise ValueError('Invalid FBX inspection receipt.')
        elif mode=='retarget':
            takes=result.get('takes')
            if (not isinstance(takes,list) or not takes or
                    not all(isinstance(t,dict) and {'folder','start','frames','fps','source'}<=t.keys() for t in takes)
                    or not isinstance(result.get('source_name'),str) or not isinstance(result.get('result'),str)):
                raise ValueError('Incomplete character retarget receipt.')
            if not any(c['id']==job['id'] for c in self.characters):
                raise ValueError('The retargeted character is no longer available.')
        return result

    def character_finished(self,code,*args):
        process=self.character_process
        if process is None:return
        try:
            self._finish_character_job(code,*args)
        except Exception as error:
            # Do not let a failed completion signal strand disabled controls.
            # If a successful completion already started another worker, keep
            # that worker alive instead of claiming the new job is finished.
            detail='Character completion: '+str(error)
            self.log.append(detail)
            if self.character_process is not None and self.character_process is not process:
                return
            if self.process is not None:return
            if self.character_process is process:
                self.character_process=None
                process.deleteLater()
            self.character_refresh_queue=[]
            self.character_timer.stop()
            self.busy=False
            self.task_info.clear()
            self.progress.setRange(0,100);self.progress.setValue(0)
            self.status.setText(localized('Character processing failed. See Console.',
                                          'Ошибка обработки персонажа. Подробности в консоли.'))
            self.update_readiness()
            self.motion_view.update()

    def _finish_character_job(self,code,*args):
        if self.character_process is None:return
        self.character_output(final=True);p=self.character_process;self.character_process=None;p.deleteLater();self.character_timer.stop();self.busy=False
        job=self.character_job;complete=Path(job['output'])/'complete.json'
        if code==0 and complete.is_file() and not self.character_cancelled:
            result=self._read_character_completion(complete,job)
            mode=job['mode']
            if mode=='layer_anchors':
                self.task_info.clear()
                self.progress.setRange(0,100)
                self.progress.setValue(100)
                self.update_readiness()
                if job.get('editor')=='keyframes':
                    from .keyframe_ui import ready
                else:
                    from .prop_capture import ready
                ready(self,job)
                return
            if mode=='inspect_fbx':
                from .easy_dialog import EasyDialog
                self.task_info.clear()
                self.progress.setRange(0,100);self.progress.setValue(0)
                self.update_readiness()
                native_options = {'native_available':True} if native_cc_candidate(job['file']) else {}
                dialog=EasyDialog(result['parents'],self.character_sources(),self,**native_options)
                if dialog.exec():
                    request = {'cc_native_face':True} if getattr(dialog,'native_face',None) is not None and dialog.native_face.isChecked() else ({'cc_native_hint':True} if native_options else {})
                    self.start_character_job(dict(mode='import',file=job['file'],id=job['id'],
                        output=str(self.character_path(job['id']+'/asset')),mapping=dialog.chosen,
                        easy_source=dialog.source.currentData(),**request))
                else:self.status.setText(localized('Easy Mode · Cancelled','Сопоставление костей отменено'))
                dialog.deleteLater()
                return
            saved=True
            if mode in {'adopt','import','retarget'}:
                if mode=='adopt':
                    changed=result['characters']
                    characters=[*self.characters,*changed]
                elif mode=='import':
                    c=dict(id=job['id'],name=Path(job['file']).stem,kind=result['kind'],asset=job['id']+'/asset',visible=True)
                    if job.get('preset'):
                        from .mannequins import PRESETS
                        c.update(preset=job['preset'],name=PRESETS[job['preset']])
                    changed=[c]
                    characters=[*self.characters,c]
                else:
                    old=next(c for c in self.characters if c['id']==job['id'])
                    c=dict(old,animation=job['animation'],takes=result['takes'],source_name=result['source_name'],result=result['result'])
                    c.pop('_starts',None)
                    c.pop('needs_retarget',None)
                    changed=[c]
                    characters=[c if row is old else row for row in self.characters]
                saved=self.save_characters(characters)
                if saved:
                    for c in changed:self.request_character(c)
                    self.append_character_rows()
            self.progress.setRange(0,100);self.progress.setValue(100 if saved else 0)
            if mode=='export_group':
                self.status.setText(localized('FBX files saved in ', 'Файлы FBX сохранены в ') + job['directory'])
            elif saved:self.status.setText(f'Character ready · {result["seconds"]:.1f}s')
            else:self.character_refresh_queue=[]
            if saved and mode=='import' and job.get('cc_auto_native') is True:
                if result.get('cc_native_face',{}).get('status')=='ready':
                    hint=localized(
                        'CC4: original jaw/eye bones and corrective shapes imported.',
                        'CC4: импортированы исходные кости челюсти и глаз и корректирующие шейпы.')
                else:
                    hint=localized(
                        'CC4: imported in compatible shape mode. See Console for native validation details.',
                        'CC4: импортирован в режиме совместимых шейпов. Подробности проверки нативной мимики в консоли.')
                self.status.setText(hint);self.log.append(hint)
            if (saved and mode=='import' and job.get('cc_native_hint') is True
                    and result.get('cc_expression_bake',{}).get('status')=='applied'):
                hint=localized(
                    'CC4: standard face imported. To try native jaw and eye bones, use File → Advanced Character Import.',
                    'CC4: стандартная мимика импортирована. Нативные кости челюсти и глаз: Файл → Расширенный импорт персонажа.')
                self.status.setText(hint);self.log.append(hint)
            if saved and mode=='adopt':
                ident=job.get('selected')
                if not ident:
                    self.solo_mannequin.setChecked(True)
                elif not job.get('auto_retarget') or job.get('capture_face'):
                    from .mannequins import focus
                    focus(self,next(c for c in changed if c['id']==ident))
                if job.get('capture_face'):
                    # Preserve the rig for manual use even if the optional face job fails.
                    self.track_face_toggled(True)
                    if self.busy and self.current_stage=='face_track':
                        if ident:self._retarget_after_face=(self.character_root,ident)
                        return
                elif ident and job.get('auto_retarget'):
                    self.retarget_capture(ident)
                    if self.busy:return
            if saved and mode in ('import','retarget') and (c.get('preset') or job.get('mapping') or job.get('focus_after')):
                from .mannequins import focus
                focus(self,c)
                if self.people_state and sum(bool(row.get('takes')) for row in self.characters)>1:
                    self.solo_mannequin.setChecked(False)
            if saved and mode=='import' and job.get('easy_source'):
                self.retarget_character(c,job['easy_source'])
                return
        else:
            self.character_refresh_queue=[]
            self.status.setText(localized('Character job cancelled.', 'Обработка персонажа отменена.')
                                if self.character_cancelled else
                                localized('Character processing failed. See Console.', 'Ошибка обработки персонажа. Подробности в консоли.'))
            self.log.append(self.character_buffer);self.progress.setRange(0,100);self.progress.setValue(0)
        self.task_info.setText('');self.update_readiness();self.motion_view.update()
        if job.get('refresh_label'):
            self.next_character_refresh()

    def cancel_character(self):
        from shiboken6 import isValid
        p=self.character_process
        if not p or self.character_cancelled:return
        self.character_cancelled=True
        self.character_line=localized('Cancelling character job...', 'Отмена обработки персонажа…')
        self.cancel_button.setEnabled(False)

        def stop_started():
            if self.character_process is not p or not isValid(p):return
            if not p.processId():
                return
            if os.name!='nt':
                p.kill()
                return
            helper=QProcess(self);self._character_killer=helper
            def fallback(error):
                if error==QProcess.FailedToStart:
                    if self.character_process is p and isValid(p):p.kill()
                    if getattr(self,'_character_killer',None) is helper:self._character_killer=None
                    if isValid(helper):helper.deleteLater()
            def done(code,_):
                if code and self.character_process is p and isValid(p):p.kill()
                if getattr(self,'_character_killer',None) is helper:self._character_killer=None
                if isValid(helper):helper.deleteLater()
            helper.errorOccurred.connect(fallback)
            helper.finished.connect(done)
            helper.start('taskkill.exe',['/PID',str(p.processId()),'/T','/F'])

        # Cancel can be pressed before QProcess has acquired its actual PID.
        if p.processId():
            stop_started()
        elif p.state()!=QProcess.NotRunning:
            p.started.connect(stop_started)

    def request_character(self,c):
        path=self.character_path(c['asset']);self.character_loader.request(path)

    def character_ready(self,key,data):
        if self.character_loader.stop or data['epoch']!=self.character_loader.epoch:return
        self.character_assets[key]=data
        if data['asset'].get('layers_paused') and hasattr(self,'fusion_layers_notice'):
            self.fusion_layers_notice.show()
        if self.status.text()=='Loading original character textures...':self.status.setText(localized('Character preview ready.', 'Предпросмотр персонажа готов.'))
        if self.motion_view.joints is None and not self.motion_view._camera_initialized:
            v=data['asset']['vertices'];lo=v.min(0);hi=v.max(0)
            self.motion_view.scene_center=(lo+hi)*.5
            self.motion_view.distance=max(2.,float(np.linalg.norm(hi-lo))*1.5)
            self.motion_view._camera_initialized=True
        self.motion_view.update()

    def character_draws(self):
        from bisect import bisect_right
        from .mannequins import solo_id
        only=solo_id(self)
        time_=self.motion_view.scene_time
        for c in self.characters:
            if only and c['id']!=only:continue
            if not only and self.solo_mannequin.isChecked():continue
            if not c.get('visible',True):continue
            path=self.character_path(c['asset']);frame=0;transform=None;take=None
            if c.get('takes'):
                starts=c.setdefault('_starts',[t['start'] for t in c['takes']])
                i=bisect_right(starts,time_)-1
                take=c['takes'][i] if i>=0 else None
                if take is not None and time_>=take['start']+take['frames']/take['fps']:take=None
                if take is None:continue
                path=self.character_path(c['animation']+'/'+take['folder']);frame=int((time_-take['start'])*take['fps']+1e-6);transform=take.get('transform')
                scene=self.motion_view.people_scene
                if scene is not None and take.get('source'):
                    source=Path(take['source']).resolve()
                    if source in scene.by_project:
                        if scene.alignment is not None:
                            transform=scene.by_project[source].transform
                        edit=self.motion_view.camera_edit
                        if edit is not None:
                            transform=edit.transform if transform is None else edit.transform @ transform
            data=self.character_assets.get(str(path))
            if not data:
                self.character_loader.request(path,frame,self.character_path(c['asset']));continue
            matrix=self.character_loader.frame(path,frame)
            if matrix is not None:
                if data['asset'].get('layers'):
                    from .retarget.animation_layers import preview_frame
                    matrix=preview_frame(matrix,frame,*data['asset']['layers'])
                # A draw packet gets the current face weights without changing
                # the shared loader asset, saved animation, or body palette.
                if take is not None or 'cc_native_preview' in data['asset']:
                    data = self.character_face_draw(c, take, data, frame)
                native = data['asset'].get('cc_native_preview')
                if native is not None:
                    from .retarget.cc_native import sample_native
                    from .retarget.face_preview import patch_native_palette
                    if take is not None and self.track_face.isChecked():
                        samples = sample_native(native['plan'], dict(zip(
                            data['asset']['face_native_channels'], data['native_face_row'])))
                        matrix = patch_native_palette(matrix, native['descriptor'], samples)
                    # Off/rest keeps the body-only palette and neutral raw shapes.
                yield c,data,matrix,frame,transform
