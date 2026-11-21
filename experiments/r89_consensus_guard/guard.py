"""Select a late incumbent only when every available spectral readout ranks it in the lower half."""
import numpy as np


def percentile(values):
    values = np.asarray(values,dtype=float)
    return (np.searchsorted(np.sort(values),values,side="right")-1)/max(1,len(values)-1)


def protected_action(current, original, new, challenger, contrast_inside, views):
    if new is None or new in current or not current or len(current)>25:
        return None
    signals = [np.asarray(a) for a in views if a is not None and len(a)==len(current) and np.isfinite(a).all()]
    if len(signals)<2:
        return None
    if len(current)<25:
        return [len(current),new] if challenger-min(contrast_inside)>=.3 else None
    percent = np.stack([percentile(a) for a in signals])
    worst,average = percent.max(axis=0),percent.mean(axis=0)
    eligible = [j for j in range(10,len(current)) if current[j] in original and
                (current[j] in current[:j] or current[j] not in current[j+1:])]
    if not eligible:
        return None
    j = min(eligible,key=lambda i:(worst[i],average[i],-i))
    return [j,new] if worst[j]<=.50 and challenger-contrast_inside[j]>=.3 else None
