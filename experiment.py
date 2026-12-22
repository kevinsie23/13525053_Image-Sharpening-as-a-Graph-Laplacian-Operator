from pathlib import Path
import csv, time
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parent
out = root / 'results'
out.mkdir(exist_ok=True)
methods = ['Input', 'Standard', 'Threshold', 'Difference', 'Similarity']

def smooth(x, radius=2):
    k = np.arange(-radius, radius+1)
    g = np.exp(-0.5*(k/1.5)**2)
    g /= g.sum()
    for axis in (0, 1):
        pads = [(0,0), (0,0)]
        pads[axis] = (radius, radius)
        z = np.pad(x, pads, mode='symmetric')
        v = z.swapaxes(axis, 0)
        n = x.shape[axis]
        x = sum(a * v[i:i+n] for i, a in enumerate(g)).swapaxes(axis, 0)
    return x

def weights(d, method):
    if method == 'Standard':
        return np.ones_like(d)
    if method == 'Threshold':
        boost = np.floor(45*d/255)
        return np.where(d > 20,
            boost/np.maximum(d, 1), 0)
    q = (d/20)**2
    if method == 'Difference':
        return q/(1 + q)
    if method == 'Similarity':
        return 1/(1 + q)
    raise ValueError(method)

def sharpen(x, method):
    x = np.asarray(x, dtype=float)
    y = x.copy()
    for a, b in [(x, y), (x.T, y.T)]:
        diff = a[:, :-1] - a[:, 1:]
        w = weights(abs(diff), method)
        delta = w * diff
        b[:, :-1] += delta
        b[:, 1:] -= delta
    return y

def patch_test(x, method):
    idx = np.arange(64).reshape(8, 8)
    L = np.zeros((64, 64))
    v = x.ravel()
    for grid in (idx, idx.T):
        for i, j in zip(grid[:, :-1].flat,
                        grid[:, 1:].flat):
            w = weights(abs(v[i]-v[j]), method)
            L[i,i] += w
            L[j,j] += w
            L[i,j] -= w
            L[j,i] -= w
    lam, U = np.linalg.eigh(L)
    c = U.T @ v
    y = U @ ((1 + lam) * c)
    err = abs(y-sharpen(x, method).ravel()).max()
    assert err < 1e-9 and min(lam) > -1e-10
    assert np.allclose(L, (U*lam)@U.T)
    unseen=set(range(64))
    count=0
    while unseen:
        count+=1
        todo=[unseen.pop()]
        while todo:
            new=unseen.intersection(np.where(L[todo.pop()]<0)[0])
            unseen-=new
            todo.extend(new)
    assert count == sum(abs(lam)<1e-9)
    np.savetxt(out/(method+'.csv'),np.c_[lam,c,(1+lam)*c],delimiter=',',header='lambda,before,after')
    return [method, int((L<0).sum()//2),count,lam[-1],err]

def score(ref,y):
    p = 10*np.log10(255**2/np.mean((ref-y)**2))
    a,b,aa,bb,ab = [smooth(z,5) for z in (ref,y,ref*ref,y*y,ref*y)]
    s = ((2*a*b+2.55**2)*(2*(ab-a*b)+7.65**2) /
        ((a*a+b*b+2.55**2)*(aa+bb-a*a-b*b+7.65**2)))
    return p,s[5:-5,5:-5].mean()

def check(x):
    z=np.pad(x,1,mode='symmetric')
    direct=5*x-z[2:,1:-1]-z[:-2,1:-1]-z[1:-1,2:]-z[1:-1,:-2]
    m,n=x.shape
    u,v=np.ogrid[:m,:n]
    gain=5-2*np.cos(2*np.pi*u/m)-2*np.cos(2*np.pi*v/n)
    periodic=5*x-sum(np.roll(x,k,a) for k in (-1,1) for a in (0,1))
    fft=np.fft.ifft2(gain*np.fft.fft2(x)).real
    e=abs(direct-sharpen(x,'Standard')).max(),abs(fft-periodic).max()
    assert max(e)<1e-9
    return e

def save(name,header,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)

def main():
    rows,checks=[],[]
    for m in methods[1:]:
        sharpen(np.zeros((512,768)),m)
    for i in range(1,6):
        ref=np.asarray(Image.open(root/'images'/f'kodim0{i}.png').convert('L'),float)
        blur=smooth(ref)
        checks.append([i,*check(blur)])
        if i==2:
            patch=blur[194:202,258:266]
            np.savetxt(out/'patch.csv',patch,delimiter=',')
            stats=[patch_test(patch,m) for m in methods[1:]]
            print(stats,flush=True)
            save('spectrum.csv','method edges components largest error',stats)
        for seed in range(6):
            sigma=5 if seed else 0
            rng=np.random.default_rng(100*i+seed)
            x=np.clip(blur+rng.normal(0,sigma,blur.shape),0,255)
            for m in methods:
                if m=='Input':
                    y,dt=x,0
                else:
                    start=time.perf_counter()
                    y=sharpen(x,m)
                    dt=1000*(time.perf_counter()-start)
                    assert abs(x.mean()-y.mean())<1e-9
                    y=y.clip(0,255)
                rows.append([i,seed,sigma,m,*score(ref,y),dt])
                if seed <= 1:
                    Image.fromarray(y.round().astype('uint8')).save(out/f'K{i:02d}_{seed}_{m}.png')
        print('Completed',i,flush=True)
    save('checks.csv','image reflected_error fft_error',checks)
    save('runs.csv','image trial sigma method PSNR SSIM ms',rows)
    summary=[]
    for sigma in (0,5):
        for m in methods:
            a=np.array([r[4:] for r in rows if r[2:4]==[sigma,m]])
            summary.append([sigma,m,*a[:,:2].mean(axis=0),np.median(a[:,2])])
    save('summary.csv','sigma method mean_PSNR mean_SSIM median_ms',summary)
    print(summary)
if __name__=='__main__':
    main()
