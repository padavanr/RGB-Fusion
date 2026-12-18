import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow

from mocap import fusion_about as about, language


class CreditsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_authors_and_roles_in_both_languages(self):
        for locale, title in [('ru','Об авторах'),('en','About the authors')]:
            with patch.object(language,'_active_language',locale):
                w = QMainWindow()
                unrelated = w.menuBar().addMenu('File')
                menu = w.menuBar().addMenu('Help')
                w.check_system_action = menu.addAction('Check')
                about.add_credits(w)
                self.assertIn(w.fusion_about,menu.actions())
                self.assertNotIn(w.fusion_about,unrelated.actions())
                self.assertEqual(w.fusion_about.text(),title+'…')
                box = about.dialog(w)
                self.assertEqual(box.windowTitle(),title)
                labels = [l.text() for l in box.findChildren(QLabel)]
                self.assertIn('v'+about.VERSION,labels)
                self.assertEqual([(k,v) for k,v,_ in about.credits()],
                                 [('RGB MoCap','Toyxyz'),('RGB Fusion','Igor Rykov'),('AnimForge','Kirill Batashov')])
                for name,author,role in about.credits():
                    self.assertIn('<b>'+name+'</b>',labels)
                    self.assertIn('<b>'+author+'</b>',labels)
                    self.assertIn(role,labels)
                w.deleteLater()
