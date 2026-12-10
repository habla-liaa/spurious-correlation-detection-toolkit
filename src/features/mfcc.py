import torch
import torchaudio
import tqdm
import pandas as pd
import numpy as np

from src.features.segmentation import calculate_segmenter_params
from src.utils import load_audio


def get_mfcc_torch(audio_signal, mfcc_tf):
    return mfcc_tf(audio_signal).squeeze(0).transpose(0, 1).contiguous().numpy().astype('float32')


def instanciate_mfcc(params):
    mfcc_tf = torchaudio.transforms.MFCC(
        sample_rate=16000,
        n_mfcc=params.get("n_mfcc", 20),
        melkwargs=params.get("melkwargs", {})
    ).double()
    return mfcc_tf


def get_name(**kwargs):
    name = "mfcc"
    if kwargs.get('concatenate_audio_segments'):
        name += "-concatAudioSegs"
    elif kwargs.get('concatenate_segments'):
        name += "-concatSegs"
    
    if kwargs.get('ignore_c0'):
        name += "-ignoreC0"
    
    if kwargs.get('segmenter'):
        name += f"-segSize_{kwargs['segmenter']['size']}-segOverlap_{kwargs['segmenter'].get('overlap', 0)}"
    name += f"-n_mfcc_{kwargs.get('n_mfcc', 20)}"
    for c, v in kwargs.get('melkwargs', {}).items():
        name += f"-{c}_{v}"
    return name



def extract_segment_mfccs(audio_signal, segments, extractor, params, min_samples, audio_file, sample_rate):
    total_len = audio_signal.shape[1]
    for segment in segments.itertuples(index=False):
        start_sample = max(0, int(round(segment.start * sample_rate)))
        end_sample = min(total_len, int(round(segment.end * sample_rate)))
        if end_sample - start_sample < min_samples:
            continue
        try:
            mfcc_res = get_mfcc_torch(audio_signal[:, start_sample:end_sample], extractor)
            if params.get('ignore_c0'):
                mfcc_res = mfcc_res[:, 1:]
        except Exception as exc:
            raise RuntimeError(f"Error processing segment {segment} of file {audio_file}: {exc}") from exc
        if mfcc_res is not None:
            yield mfcc_res


def get_embeddings(alignment_df, params):
    features = []
    alignment_df = alignment_df.reset_index(drop=True)
    extractor = instanciate_mfcc(params)
    min_samples = params.get('melkwargs', {}).get('n_fft', 400)
    for (audio_file, sample_id), segments in tqdm.tqdm(alignment_df.groupby(['file', 'sample_id']),
                                                       total=len(alignment_df.file.unique())):

        sample_rate = 16000
        audio_signal = load_audio(audio_file, sample_rate=sample_rate, torch_format=True)
        segments_res = list(extract_segment_mfccs(audio_signal, segments, extractor, params, min_samples,
                                                  audio_file, sample_rate))
        if not segments_res:
            continue

        if params.get('concatenate_segments'):
            features.append({'file': audio_file, 'sample_id': sample_id, 'features': np.concatenate(segments_res)})
        else:
            for mfcc_res in segments_res:
                features.append({'file': audio_file, 'sample_id': sample_id, 'features': mfcc_res})

    features_df = pd.DataFrame(features)
    if params.get('segmenter'):
        stride, frames = calculate_segmenter_params(params['segmenter'], 
                                                    params.get('melkwargs', {}).get('hop_length', 160) / sample_rate)
        segmented_features = []
        for row in features_df.itertuples(index=False):
            segment_feature = row.features
            for i in range(0, len(segment_feature), stride):
                interval = segment_feature[i:i + frames]
                segmented_features.append({
                    'file': row.file, 'sample_id': row.sample_id,
                    'features': interval,
                })
        features_df = pd.DataFrame(segmented_features)
    return features_df
