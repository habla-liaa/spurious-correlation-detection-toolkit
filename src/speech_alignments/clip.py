import numpy as np

from src.utils import log

def get_name(**kwargs):
    name = 'clip'
    for c, v in kwargs.items():
        name += f'-{c[0]}_{v}'
    return name


def clip_alignment(aligns, params):    
    aligns['duration'] = aligns['end'] - aligns['start']
    sample_duration = aligns.groupby('sample_id').duration.sum().reset_index()
    if params['type'] == 'mean':
        threshold = sample_duration['duration'].mean()
    elif params['type'] == 'median':
        threshold = sample_duration['duration'].median()
    elif params['type'] == 'quantile':
        threshold = sample_duration['duration'].quantile(params['quantile'])
    elif params['type'] == 'min':
        threshold = sample_duration['duration'].min()
    elif params['type'] == 'fixed':
        threshold = params['value']
    else:
        raise ValueError(f"Unknown clip type: {params['type']}")
    threshold = round(threshold, 2)
    log(f"Clipping alignments to {threshold} seconds based on method '{params['type']}'", indent=5)
        
    if params.get('drop_shorter', False):
        sample_to_keep = sample_duration[sample_duration['duration'] >= threshold]['sample_id'].tolist()
    else:
        sample_to_keep = sample_duration['sample_id'].tolist()
    amount_shorter = int((sample_duration['duration'] < threshold).sum())
    log(f"{len(sample_duration) - amount_shorter} samples cut to {threshold}s, {amount_shorter} shorter samples "
        f"{'dropped' if params.get('drop_shorter', False) else 'kept whole'}", indent=5)
    clipped_aligns = aligns[aligns.sample_id.isin(sample_to_keep)].copy()
    clipped_aligns = clipped_aligns.reset_index(drop=True)

    if params['keep_from'] not in ['start', 'random']:
        raise ValueError(f"Unknown keep_from method: {params['keep_from']}")

    rng = np.random.default_rng(params.get('seed', 0))
    to_discard = []
    for _, group in clipped_aligns.groupby('sample_id'):
        acum = 0
        if params['keep_from'] == 'start':
            ordered_indexes = group.sort_values('start').index
        else:
            ordered_indexes = rng.permutation(group.sort_values('start').index)
        for idx in ordered_indexes:
            row = clipped_aligns.loc[idx]
            if acum >= threshold:
                to_discard.append(idx)
            elif acum + row['duration'] >= threshold:
                clipped_aligns.at[idx, 'end'] = threshold - acum + row['start']
                acum += row['duration']
            else:
                acum += row['duration']
    clipped_aligns = clipped_aligns.drop(to_discard).sort_values(['sample_id', 'start']).reset_index(drop=True)

    clipped_aligns['duration'] = clipped_aligns['end'] - clipped_aligns['start']
    expected_duration = sample_duration.set_index('sample_id')['duration'].clip(upper=threshold)
    clipped_duration = clipped_aligns.groupby('sample_id').duration.sum()
    assert (clipped_duration.round(2) == expected_duration.loc[clipped_duration.index].round(2)).all(), "WARNING:: Clipping did not result in the expected duration for all samples. Please check the parameters and the resulting alignments."
    
    return clipped_aligns
