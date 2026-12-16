from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mocap.face_data import CHANNELS as CAPTURE_CHANNELS
from mocap.face_rig import (CHANNELS, GROUPS, auto_map, auto_profile, channel_label,
                            load_profile, save_profile, validate_profile)


def jaw(**changes):
    return {**dict(kind="bone", channel="jawOpen", target="Jaw", transform="rotation",
                   axis="X", amount=-25), **changes}


def profile(*bindings):
    return {"version": 1, "bindings": list(bindings)}


class FaceRigTest(unittest.TestCase):
    def test_complete_channels_and_bilingual_groups(self):
        self.assertEqual(CHANNELS, tuple(CAPTURE_CHANNELS))
        self.assertEqual(len(CHANNELS), 52)
        self.assertCountEqual([c for _, _, group in GROUPS for c in group], CHANNELS)
        self.assertEqual(auto_map(CHANNELS), {c: c for c in CHANNELS})
        for russian in (True, False):
            self.assertEqual(len({channel_label(c, russian) for c in CHANNELS}), 52)

    def test_conservative_names_and_subject_sides(self):
        self.assertEqual(auto_map(["Face:blendShape1.EyeBlinkLeft", "BS_eye_blink.R",
                                   "L_smile", "MouthSmileRight", "A03_Brow_Outer_Up_R",
                                   "mouth_left", "jaw_Open", "face|teeth:JawForward"]), {
            "eyeBlinkLeft": "Face:blendShape1.EyeBlinkLeft", "eyeBlinkRight": "BS_eye_blink.R",
            "mouthSmileLeft": "L_smile", "mouthSmileRight": "MouthSmileRight",
            "browOuterUpRight": "A03_Brow_Outer_Up_R", "mouthLeft": "mouth_left",
            "jawOpen": "jaw_Open", "jawForward": "face|teeth:JawForward",
        })
        self.assertEqual(auto_map(["smile", "blink", "left", "jaw", "eyeLookL", "jawOpenCorrective",
                                   "jawOpen.001", "smile_C", "leftSmileRight"]), {})

    def test_ties_do_not_depend_on_order_and_exact_name_wins(self):
        names = ["leftBlink", "blink_L"]
        self.assertEqual(auto_map(names), {})
        self.assertEqual(auto_map(reversed(names)), {})
        self.assertEqual(auto_map(names + ["eyeBlinkLeft"]*2), {"eyeBlinkLeft": "eyeBlinkLeft"})
        self.assertEqual(auto_profile(["jaw_open"])["bindings"], [
            dict(channel="jawOpen", kind="morph", target="jaw_open", amount=1.0)])

    def test_multiple_outputs_and_additive_sources(self):
        p = profile(jaw(), jaw(channel="jawForward"), jaw(axis="Y"),
                    jaw(transform="location", amount=-.005),
                    dict(kind="morph", channel="jawOpen", target="Рот", amount=.8))
        check = validate_profile(p, ["Рот"], ["Jaw"])
        self.assertEqual(check, p)
        check["bindings"][0]["amount"] = 0
        self.assertEqual(p["bindings"][0]["amount"], -25)
        self.assertEqual(validate_profile(profile()), auto_profile([]))

    def test_reject_invalid_bindings_and_missing_targets(self):
        for row in [jaw(kind="script"), jaw(expression="a"), jaw(axis="XYZ"), jaw(target=" "),
                    jaw(target="Jaw\0"), jaw(transform="scale"), jaw(channel="smile"),
                    jaw(amount=True), jaw(amount=float("inf")), jaw(amount=float("nan")),
                    jaw(amount="1"), jaw(amount=181), jaw(transform="location", amount=-1.01),
                    dict(kind="morph", channel="jawOpen", target="A", amount=10.1)]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                validate_profile(profile(row))
        for p in (None, {}, {"version": True, "bindings": []}, profile(jaw(), jaw(amount=1)),
                  dict(profile(), script="1+1")):
            with self.assertRaises(ValueError):
                validate_profile(p)
        with self.assertRaises(ValueError):
            validate_profile(profile(jaw()), bones=["jaw"])
        with self.assertRaises(ValueError):
            validate_profile(auto_profile(["jawOpen"]), morphs=[])

    def test_roundtrip_and_failed_replace_keep_the_original(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rig.json"
            original = profile(jaw(target="Челюсть"))
            save_profile(path, original)
            with self.assertRaises(ValueError):
                save_profile(path, profile(jaw(amount=float("nan"))))
            with patch.object(Path, "replace", side_effect=PermissionError), self.assertRaises(PermissionError):
                save_profile(path, profile())
            self.assertEqual(load_profile(path, bones=["Челюсть"]), original)
            self.assertEqual(list(path.parent.iterdir()), [path])
            path.write_text('{"version":1,"bindings":[],"bindings":[]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_profile(path)


if __name__ == "__main__":
    unittest.main()
