"""A scan line is a DC level plus sin/cos waves at the zeta ordinates.

NumPy only. Input and output intensities are in [0,255]. Source frames are
used to fit the amplitudes. The reconstruction has no original-frame blend.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np

GAMMA = np.loadtxt(Path(__file__).with_name('zeros.txt'), dtype=float)
SPAN = 0.45
SAMPLES = 448
RIDGE = 0.00015


def basis(width, n):
    """Design matrix sampled at pixel centres in [-0.45,0.45]."""
    x = ((np.arange(width)+.5)*(2*SPAN/width)-SPAN)
    a = GAMMA[:n,None]*x[None,:]
    return np.vstack([np.ones(width),np.cos(a),np.sin(a)])


def fit_matrix(width, n):
    """Return maps for row vectors: intensity -> weights -> intensity."""
    if not (1 <= n <= len(GAMMA)):
        raise ValueError(f'n must be between 1 and {len(GAMMA)}')
    a = basis(min(width,SAMPLES), n)
    b = basis(width,n)
    # Smaller of primal and dual ridge systems, solved in double precision.
    g = a@a.T if a.shape[0]<=a.shape[1] else a.T@a
    g.flat[::len(g)+1] += RIDGE
    p = (np.linalg.solve(g,a).T if a.shape[0]<=a.shape[1]
         else np.linalg.solve(g,a.T))
    return p,b


class Zeta:
    def __init__(self,width):
        self.width = int(width)
        self.samples = min(self.width,SAMPLES)
        # Exact fractional area resampling of each scanline.
        u = np.linspace(0,self.width,self.samples+1)
        self._i = np.minimum(u.astype(int),self.width-1)
        self._t = (u-self._i).astype(np.float32)
        self._src = []
        ratio=self.width/self.samples
        for offset in range(int(np.ceil(ratio))+1):
            idx=self._i[:-1]+offset
            w=(np.minimum(idx+1,u[1:])-np.maximum(idx,u[:-1])).clip(0,1)/ratio
            self._src.append((np.minimum(idx,self.width-1),w.astype(np.float32)))

    @lru_cache(maxsize=6)
    def matrix(self,n):
        # Fuse the linear steps in double precision before casting. This avoids
        # materialising and rounding the intermediate coefficients every frame.
        p,b = fit_matrix(self.width,n)
        return np.ascontiguousarray(p @ b,dtype=np.float32)

    def sample(self,luma):
        if luma.ndim!=2 or luma.shape[1]!=self.width:
            raise ValueError('A two-dimensional greyscale frame of the requested width is required')
        if self.width==self.samples:
            return luma.astype(np.float32,copy=False)
        out=np.zeros((len(luma),self.samples),np.float32)
        for idx,w in self._src:
            out+=luma[:,idx]*w
        return out

    def signal(self,luma,n=512):
        return self.sample(luma) @ self.matrix(int(n))

    def render(self,luma,n=512):
        a=self.signal(luma,n)
        return (a+0.5).clip(0,255).astype(np.uint8)
