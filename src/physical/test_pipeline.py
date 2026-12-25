import unittest,numpy as np,cv2,json
from pathlib import Path
from process_episode import project,transform,runs,resample,curves
class Tests(unittest.TestCase):
 def test_projection(self):np.testing.assert_allclose(project([[2,3]],np.eye(3)),[[2,3]])
 def test_transform(self):np.testing.assert_allclose(transform([[1,2]],[3,4],np.pi/2),[[4,6]],atol=1e-9)
 def test_split(self):
  p=np.arange(12).reshape(6,2);r=runs(p,np.array([1,1,0,1,1,0],bool));self.assertEqual(len(r),2);self.assertTrue(all(len(x)==2 for x in r))
 def test_spacing(self):np.testing.assert_allclose(resample(np.array([[0.,0],[.02,0]]),.01),[[0,0],[.01,0],[.02,0]])
 def test_segmentation(self):
  im=np.zeros((200,200,3),np.uint8);im[:,50:60]=(0,255,255);cfg=json.loads(Path('config.json').read_text());cfg['front_roi']=[0,1,0,1];r,m=curves(im,np.diag([.001,.001,1]),cfg);self.assertEqual(len(r),2)
if __name__=='__main__':unittest.main()
