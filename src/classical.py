"""Classical (non-learning) segmentation baselines from the CEN 415 syllabus.

Code provenance: written for this project with scikit-image / scikit-learn / SciPy.
Every method first finds the whole tumour (WT) from intensity, cleans it with
morphology, then splits tumour core (TC) and enhancing tumour (ET) with one
shared rule on T1ce, so that the three methods differ only in the WT step.
"""
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_multiotsu, threshold_otsu
from skimage.segmentation import morphological_chan_vese
from sklearn.cluster import MiniBatchKMeans

FLAIR, T1, T1CE, T2 = 0, 1, 2, 3
BALL = ndimage.generate_binary_structure(3, 1)


def postprocess(mask, brain, min_size=500):
    """Opening, keep the largest 3D component, fill holes slice by slice."""
    mask = mask & brain
    mask = ndimage.binary_opening(mask, structure=BALL, iterations=2)
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    biggest = int(np.argmax(sizes)) + 1
    if sizes[biggest - 1] < min_size:
        return np.zeros_like(mask)
    mask = lab == biggest
    return np.stack([ndimage.binary_fill_holes(s) for s in mask])


def wt_multiotsu(img, brain):
    flair = img[:, FLAIR]
    thr = threshold_multiotsu(flair[brain], classes=3)[-1]
    return postprocess(flair > thr, brain)


def wt_kmeans(img, brain, k=4, seed=42):
    feats = np.moveaxis(img, 1, -1)[brain]                    # (N,4)
    rng = np.random.default_rng(seed)
    sample = feats[rng.choice(len(feats), size=min(60000, len(feats)), replace=False)]
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=4096).fit(sample)
    tumour_cluster = int(np.argmax(km.cluster_centers_[:, FLAIR]))   # brightest on FLAIR
    lab = np.zeros(brain.shape, bool)
    lab[brain] = km.predict(feats) == tumour_cluster
    return postprocess(lab, brain)


def wt_chanvese(img, brain, iterations=25):
    """Morphological ACWE (a fast approximation of the Chan-Vese energy),
    initialised from the multi-Otsu mask on each axial slice."""
    flair = img[:, FLAIR]
    thr = threshold_multiotsu(flair[brain], classes=3)[-1]
    init = flair > thr
    out = np.zeros_like(brain)
    for z in range(flair.shape[0]):
        if init[z].sum() < 20:
            continue
        ys, xs = np.where(brain[z])
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        im = flair[z, y0:y1, x0:x1]
        ls = morphological_chan_vese(im, num_iter=iterations, init_level_set=init[z, y0:y1, x0:x1].astype(np.int8),
                                     smoothing=1, lambda1=1, lambda2=1)
        seg = ls.astype(bool)
        # ACWE returns two phases; keep the brighter one as tumour.
        if seg.any() and (~seg).any() and im[seg].mean() < im[~seg].mean():
            seg = ~seg
        out[z, y0:y1, x0:x1] = seg
    return postprocess(out & brain, brain)


def split_core(img, wt, min_size=50):
    """Shared TC/ET rule: ET = Otsu-bright T1ce voxels inside WT;
    TC = ET plus the regions it encloses (necrotic core), filled per slice."""
    label = np.zeros(wt.shape, np.uint8)
    if wt.sum() < 100:
        return label
    t1ce = img[:, T1CE]
    et = wt & (t1ce > threshold_otsu(t1ce[wt]))
    et = ndimage.binary_opening(et, structure=BALL)
    lab, n = ndimage.label(et)
    if n:
        sizes = ndimage.sum(et, lab, range(1, n + 1))
        et = np.isin(lab, 1 + np.where(sizes >= min_size)[0])
    tc = np.stack([ndimage.binary_fill_holes(s) for s in et]) & wt
    label[wt] = 2                 # edema
    label[tc & ~et] = 1           # necrotic / non-enhancing core
    label[et] = 3                 # enhancing tumour
    return label


WT_METHODS = {"multiotsu": wt_multiotsu, "kmeans": wt_kmeans, "chanvese": wt_chanvese}


def segment(method, img, brain):
    return split_core(img, WT_METHODS[method](img, brain))
