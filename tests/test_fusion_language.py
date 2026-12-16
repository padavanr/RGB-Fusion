"""Local language choices should not depend on the Windows UI locale."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mocap import language


class FirstLaunchLanguage(unittest.TestCase):
    def setUp(self):
        profile = tempfile.TemporaryDirectory()
        self.addCleanup(profile.cleanup)
        home = patch.object(language, 'HOME', Path(profile.name))
        home.start()
        self.addCleanup(home.stop)
        self.ini = Path(profile.name) / 'config' / 'language.ini'

    def test_new_profile(self):
        self.assertEqual(language.preferred_language(), "en")
        self.assertFalse(self.ini.exists())

    def test_explicit_choice_takes_priority(self):
        for selected in ("ru", "en", "ru"):
            language.save_preferred_language(selected)
            self.assertEqual(language.preferred_language(), selected)

    def test_invalid_or_unrelated_setting(self):
        self.ini.parent.mkdir()
        data = b"[General]\nlanguage=xx\n[Other]\nlanguage=ru\n"
        self.ini.write_bytes(data)
        self.assertEqual(language.preferred_language(), "en")
        self.assertEqual(self.ini.read_bytes(), data)
