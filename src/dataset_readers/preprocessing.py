import tqdm
import torchaudio
import pandas as pd
from pathlib import Path
from src.utils import load_audio, log, load_pickle, save_pickle


TARGET_SAMPLE_RATE = 16000

def load_or_compute_sample_rates(files, sample_rates_path):
    sample_rates = load_pickle(sample_rates_path, cache=True)
    known = dict(zip(sample_rates['file'], sample_rates['sample_rate'])) if sample_rates is not None else {}

    missing = [file for file in files.unique() if file not in known]
    if missing:
        for file in tqdm.tqdm(missing, desc="Reading sample rates"):
            known[file] = torchaudio.info(file).sample_rate
        save_pickle(pd.DataFrame({'file': list(known.keys()), 'sample_rate': list(known.values())}), sample_rates_path)
    log(f"SAMPLE RATES: {len(files.unique()) - len(missing)} cached, {len(missing)} read", indent=2)
    return files.map(known).astype(int).to_numpy()


def adjust_audio_sample_rates(subset_experiment_path, float_output=False):
    resample_experiment_path = subset_experiment_path / 'resampled'
    resample_audios_path = resample_experiment_path / 'audios'
    resample_audios_path.mkdir(parents=True, exist_ok=True)
    
    metadata = load_pickle(subset_experiment_path / 'metadata.pkl', cache=True)
    metadata = metadata.assign(sample_rate=load_or_compute_sample_rates(metadata['file'], resample_experiment_path / 'sample_rates.pkl'))

    if len(metadata.sample_rate.unique()) == 0:
        return resample_experiment_path
    
    min_sample_rate = metadata.sample_rate.min()
    if len(metadata.sample_rate.unique()) > 1:
        log(f'WARNING: Found multiple sample rates in the dataset: {metadata.sample_rate.unique()}. Resampling to the minimum sample rate: {min_sample_rate} Hz.')

    for i, row in tqdm.tqdm(metadata.iterrows(), total=len(metadata), desc="Resampling audios"):
        audio_path = Path(row['file'])
        if audio_path.suffix.lower() == '.wav' and row['sample_rate'] == min_sample_rate == TARGET_SAMPLE_RATE:
            continue
        resampled_file_path = resample_audios_path / f"{row['sample_id']}-sr_{TARGET_SAMPLE_RATE}.wav"
        if not resampled_file_path.exists():
            audio_signal = load_audio(audio_path, sample_rate=min_sample_rate, torch_format=True)
            if min_sample_rate != TARGET_SAMPLE_RATE:
                audio_signal = torchaudio.functional.resample(audio_signal, min_sample_rate, TARGET_SAMPLE_RATE)
            # 16-bit (the default) would clip the peaks above 0 dBFS of the strictly linear normalization
            save_params = {'encoding': 'PCM_F', 'bits_per_sample': 32} if float_output else {}
            torchaudio.save(resampled_file_path, audio_signal, TARGET_SAMPLE_RATE, **save_params)
        metadata.at[i, 'file'] = str(resampled_file_path)

    metadata = metadata.drop(columns=['sample_rate'])
    save_pickle(metadata, resample_experiment_path, 'metadata')
    return resample_experiment_path


def compute_target_from_aligns(metadata_path, aligns_path, target_name):
    metadata = load_pickle(metadata_path / 'metadata.pkl', cache=True)
    aligns = load_pickle(aligns_path / 'aligns.pkl', cache=True)

    if target_name in metadata.columns:
        return 

    if target_name in ['total_segment_duration', 'mean_segment_duration']:
        aligns = aligns.copy()
        aligns['duration'] = aligns['end'] - aligns['start']

    if target_name == 'total_segment_duration':
        target_data = aligns.groupby('sample_id')['duration'].sum().reset_index(name=target_name)
    elif target_name == 'mean_segment_duration':
        target_data = aligns.groupby('sample_id')['duration'].mean().reset_index(name=target_name)
    elif target_name == 'segment_count':
        target_data = aligns.groupby('sample_id').size().reset_index(name=target_name)
    else:
        raise ValueError(f"Unsupported target_name='{target_name}'. Expected one of: 'total_segment_duration', 'segment_count', 'mean_segment_duration'.")

    metadata = metadata.merge(target_data, on='sample_id', how='left')
    save_pickle(metadata, metadata_path, 'metadata')
    return metadata