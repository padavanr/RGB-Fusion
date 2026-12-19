"""Multi Level preserves supported height evidence, but must not invent terrain."""
import unittest
import numpy as np

from mocap.correction import prepare_contacts


class MultiLevelPlatformTests(unittest.TestCase):
    def fixture(self, landing_height):
        n = 72
        p = np.zeros((n, 4, 3), dtype=np.float32)
        p[:, :, 0] = [-.10, -.10, .10, .10]
        p[:, 1::2, 2] = .18
        # The feet leave the first plane for a trajectory with a clear apex.
        t = np.linspace(0., 1., 19)[1:-1]
        p[20:37, :, 1] = (landing_height*t + .42*np.sin(np.pi*t))[:, None]
        p[20:37, :, 2] += (.65*t)[:, None]
        p[37:, :, 1] = landing_height
        p[37:, :, 2] += .65
        probabilities = np.full((n, 4), .99, dtype=np.float32)
        probabilities[20:37] = .02
        return p, probabilities

    def test_keeps_two_measured_support_heights_without_pinning_airborne_feet(self):
        p, votes = self.fixture(.32)
        initial = p.copy()
        active, anchors, _, _, _, segments = prepare_contacts(
            p, votes, 30., None, 'normal', None, 'multi_level')
        self.assertFalse(active[22:35].any())
        self.assertTrue(active[5:16].all())
        self.assertTrue(active[43:64].all())
        self.assertEqual(len(segments), 4)
        np.testing.assert_allclose(anchors[5:16, :, 1], 0., atol=1e-6)
        np.testing.assert_allclose(anchors[43:64, :, 1], .32, atol=1e-6)
        np.testing.assert_array_equal(p, initial)

    def test_manual_height_uses_existing_contact_timing_and_keeps_source_plan(self):
        from mocap.support_height import override_plan,ease_root
        p,votes=self.fixture(0.)
        plan=prepare_contacts(p,votes,30.,None,'normal',None,'multi_level')
        changed,mask,lift=override_plan(plan,[[(23,72,.32)],[(23,72,.32)]])
        np.testing.assert_array_equal(changed[0],plan[0])
        self.assertFalse(mask[22:35].any())
        self.assertTrue(mask[43:64].all())
        np.testing.assert_allclose(changed[1][43:64,:,1],.32,atol=1.e-6)
        np.testing.assert_array_equal(changed[1][5:16],plan[1][5:16])
        np.testing.assert_allclose(plan[1][43:64,:,1],0.,atol=1.e-6)
        ease_root(changed[3],lift,plan[0],30.)
        np.testing.assert_allclose(changed[3][44:64,1],.32,atol=1.e-6)
        np.testing.assert_array_equal(changed[3][5:16,1],np.zeros(11))
        self.assertLess(float(np.max(np.abs(np.diff(changed[3][:,1])))),.09)

    def test_sparse_edit_split_and_restore(self):
        from mocap.support_height import edit,normalize
        old=[[(8,20,.25)],[(10,19,.4)]]
        a=edit(old,30,(0,),12,18,None)
        self.assertEqual(a,[[(8,12,.25),(18,20,.25)],[(10,19,.4)]])
        self.assertEqual(edit(a,30,(0,),12,18,.25),old)
        self.assertEqual(old,[[(8,20,.25)],[(10,19,.4)]])
        for bad in ([[(0,31,.1)],[]], [[(0,4,.2),(3,5,.3)],[]], [[],[(1,2,float('nan'))]]):
            with self.assertRaises(ValueError):
                normalize(bad,30)

    def test_height_round_trip_and_stale_capture_invalidation(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from mocap.foot_contacts import save_edit,read_contact_edits
        from mocap.support_height import KEY
        with TemporaryDirectory() as work:
            folder=Path(work)
            ctx={'frames':40,'fps':30.,'sources':{'hmr4d_results.pt':[20,1200]}}
            value=[[(18,33,.3)],[]]
            state=save_edit(folder,'initial',None,ctx,body={KEY:value})
            self.assertTrue(state['manual'])
            ranges,body,revision,warning=read_contact_edits(folder,'initial',ctx)
            self.assertIsNone(ranges)
            self.assertEqual(body[KEY],value)
            self.assertEqual(revision,state['revision'])
            self.assertFalse(warning)
            self.assertFalse(read_contact_edits(folder,'initial',dict(ctx,fps=60.))[1])
            state=save_edit(folder,'initial',None,ctx,body={KEY:[[],[]]})
            self.assertFalse(state['manual'])

    def test_no_invented_platform_when_inferred_landing_is_flat(self):
        p, votes = self.fixture(0.)
        active, anchors, _, _, _, _ = prepare_contacts(
            p, votes, 30., None, 'normal', None, 'multi_level')
        self.assertFalse(active[22:35].any())
        self.assertTrue(active[43:64].all())
        np.testing.assert_allclose(anchors[43:64, :, 1], 0., atol=1e-6)


if __name__ == '__main__':
    unittest.main()
