"""Damaged finite saved body boxes must never allocate huge face crops."""
import unittest
from unittest.mock import Mock
import numpy as np
from mocap.face_capture import crop


class FaceCropBoundsTests(unittest.TestCase):
    def test_bad_finite_crop_is_rejected_before_opencv_padding(self):
        image=np.zeros((720,1280,3),np.uint8)
        bad=(
            (-4999360.,-1319640.,5000640.,8680360.),
            (400.,200.,300.,250.),
            (400.,200.,500.,150.),
            (400.,200.,400.,250.),
            (1e20,1e20,1e20,1e20),
        )
        for box in bad:
            with self.subTest(box=box):
                cv=Mock()
                self.assertEqual(crop(image,np.array(box,np.float64),cv,np),(None,None))
                cv.copyMakeBorder.assert_not_called()

    def test_normal_body_and_clipped_edge_crop_unchanged(self):
        image=np.zeros((720,1280,3),np.uint8)
        cases=(
            ((400.,100.,800.,600.),(452,18,295,295),(295,295,3),(0,0,0,0)),
            ((-50.,-50.,250.,550.),(-35,-106,270,270),(164,235,3),(106,0,35,0)),
        )
        for box,expected,shape,padding in cases:
            with self.subTest(box=box):
                cv=Mock()
                returned,placement=crop(image,np.array(box,np.float32),cv,np)
                self.assertEqual(placement,expected)
                self.assertIs(returned,cv.copyMakeBorder.return_value)
                args=cv.copyMakeBorder.call_args.args
                self.assertEqual(args[0].shape,shape)
                self.assertEqual(tuple(map(int,args[1:5])),padding)


if __name__=='__main__':
    unittest.main()
