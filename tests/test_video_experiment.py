from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import json
import sys

import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'scripts'))
import run_video_experiment as video


class VideoTest(TestCase):
    def test_calibration_replay(self):
        cfg=json.loads((root/'configs/video_48.json').read_text())
        self.assertEqual(len(cfg['scores']),12)
        for key,item in cfg['scores'].items():
            model=video.restored(cfg,*key.split('_'))
            self.assertAlmostEqual(model.calibration_.threshold,item['threshold'],places=9)

    def test_exclude_empty_iou(self):
        m=np.zeros((2,4,4),bool)
        m[1,0,0]=True
        prev=m.copy()
        prev[1,0,1]=True
        r=video.overlap(m,prev,True)
        self.assertTrue(np.isnan(r[0]))
        self.assertEqual(r[1],.5)
        valid=np.ones((4,4),bool)
        valid[:,1]=False
        self.assertEqual(video.overlap(m,prev,valid)[1],1)

    def test_vote_keeps_invalid_and_filters_fragments(self):
        a=np.zeros((1,12,12),bool)
        a[0,8:,8:]=True
        b=np.zeros_like(a)
        b[0,:4,:4]=True
        b[0,7,3]=True
        valid=np.ones((12,12),bool)
        valid[8:,8:]=False
        merged=video.vote(a,b,b,valid,8)
        self.assertEqual(merged.sum(),32)
        self.assertTrue(merged[0,11,11] and merged[0,0,0])

    def test_vote_no_feedback_no_label_crossing(self):
        def identity(*args):
            y,x=np.indices((12,12))
            return y,x,np.ones_like(x,dtype=bool)
        def seq(labels):
            for j,tag in enumerate(labels):
                m=np.zeros((2,2,12,12),bool)
                if j%2==0:
                    m[0,1,2:10,2:10]=True
                yield None,None,tag,1.,m
        with patch.object(video,'correspondence',identity):
            results=list(video.aligned(seq([0,0,0,0,0]),64))
            self.assertEqual([f[3][0,2].sum() for f in results],[64,64,0,64,64])
            self.assertTrue(all(not f[3][1,2].any() for f in results))
            switched=list(video.aligned(seq([0,1,0]),64))
            self.assertFalse(switched[1][3][0,2].any())
            single=list(video.aligned(seq([0]),64))
            self.assertEqual(len(single),1)
            self.assertIsNone(single[0][4])
