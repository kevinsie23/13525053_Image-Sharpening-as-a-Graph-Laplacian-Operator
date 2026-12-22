import csv
import unittest
from experiment import np, root, out, methods, sharpen, weights, score, smooth, check, patch_test, Image

class TestSharpening(unittest.TestCase):
    def test_constants_and_boundaries(self):
        for shape in [(1,1),(1,5),(7,1),(5,6),(6,8)]:
            x=np.full(shape,128,dtype=np.uint8)
            for m in methods[1:]:
                np.testing.assert_array_equal(sharpen(x,m),x)
            check(np.random.default_rng(44).normal(size=shape))

    def test_pairwise_reference(self):
        x=np.array([[0,20,41,255],[220,5,30,30],[10,9,8,100]],float)
        for m in methods[1:]:
            y=x.copy()
            for i,j in np.ndindex(x.shape):
                for r,c in [(i-1,j),(i+1,j),(i,j-1),(i,j+1)]:
                    if not (0<=r<x.shape[0] and 0<=c<x.shape[1]):
                        continue
                    a=x[i,j]-x[r,c]
                    d=abs(a)
                    y[i,j]+={'Standard':a,
                      'Threshold':np.sign(a)*int(45*d/255) if d>20 else 0,
                      'Difference':a*d*d/(400+d*d),
                      'Similarity':a*400/(400+d*d)}[m]
            np.testing.assert_allclose(y,sharpen(x,m),atol=1e-10)
        self.assertEqual(weights(20,'Threshold'),0)
        self.assertAlmostEqual(weights(21,'Threshold')*21,3)
        self.assertAlmostEqual(weights(255,'Threshold')*255,45)

    def test_checkerboard(self):
        x=np.array([[101,99],[99,101]])
        np.testing.assert_array_equal(sharpen(x,'Standard'),[[105,95],[95,105]])

    def test_five_images(self):
        for i in range(1,6):
            x=smooth(np.asarray(Image.open(root/'images'/f'kodim0{i}.png').convert('L'),float))
            a=sharpen(x,'Difference')+sharpen(x,'Similarity')-x
            np.testing.assert_allclose(a,sharpen(x,'Standard'),atol=1e-9,rtol=0)
            if i==2:
                for m,n in zip(methods[1:],[1,45,1,1]):
                    self.assertEqual(patch_test(x[194:202,258:266],m)[2],n)

    def test_metrics(self):
        x=np.full((16,16),60.)
        y=x+5
        psnr,ssim=score(x,y)
        self.assertAlmostEqual(psnr,20*np.log10(255/5))
        self.assertAlmostEqual(ssim,(2*60*65+2.55**2)/(60**2+65**2+2.55**2))
        x=np.arange(121,dtype=float).reshape(11,11)
        y=np.flip(x,0)
        u,v=np.mgrid[-5:6,-5:6]
        w=np.exp(-(u*u+v*v)/4.5)
        w/=w.sum()
        a,b=(w*x).sum(),(w*y).sum()
        var=((x-a)**2*w).sum()+((y-b)**2*w).sum()
        cov=((x-a)*(y-b)*w).sum()
        self.assertAlmostEqual(score(x,y)[1],(2*a*b+2.55**2)*(2*cov+7.65**2)/((a*a+b*b+2.55**2)*(var+7.65**2)))

    def test_all_runs(self):
        with (out/'runs.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual({(int(r['image']),int(r['trial']),r['method']) for r in rows},
                         {(i,t,m) for i in range(1,6) for t in range(6) for m in methods})
        self.assertEqual(len(rows),150)
        with (out/'summary.csv').open() as f:
            for row in csv.DictReader(f):
                part=[r for r in rows if r['sigma']==row['sigma'] and r['method']==row['method']]
                for metric in ['PSNR','SSIM']:
                    self.assertAlmostEqual(sum(float(r[metric]) for r in part)/len(part),float(row['mean_'+metric]))
                self.assertAlmostEqual(np.median([float(r['ms']) for r in part]),float(row['median_ms']))

if __name__=='__main__':
    unittest.main(verbosity=2)
