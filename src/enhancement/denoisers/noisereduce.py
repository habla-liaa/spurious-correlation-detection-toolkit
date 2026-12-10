"""noisereduce denoiser (spectral gating). Params: stationary (required), noise_aligns (optional, stationary only: a
pickle of speech intervals, so the noise statistics come only from the non-speech of each audio), and any of DEFAULTS.
"""
import math
import re
from pathlib import Path

import numpy as np

from src.dataset_readers.preprocessing import TARGET_SAMPLE_RATE


# the input audios are already at 16 kHz, and noisereduce works at any sample rate
SAMPLE_RATE = TARGET_SAMPLE_RATE

# noisereduce.reduce_noise's defaults, except n_fft (512 instead of 1024: shorter windows suit speech)
DEFAULTS = {
    'prop_decrease': 1.0,
    'n_std_thresh_stationary': 1.5,
    'thresh_n_mult_nonstationary': 2,
    'sigmoid_slope_nonstationary': 10,
    'time_constant_s': 2.0,
    'freq_mask_smooth_hz': 500,
    'time_mask_smooth_ms': 50,
    'n_fft': 512,
    'win_length': None,
    'hop_length': None,
}
STATIONARY_ONLY = {'n_std_thresh_stationary', 'noise_aligns'}
NON_STATIONARY_ONLY = {'thresh_n_mult_nonstationary', 'sigmoid_slope_nonstationary', 'time_constant_s'}
INTEGER_PARAMS = {'n_fft', 'win_length', 'hop_length'}

SUBSET_TAG_NAMES = {
    'prop_decrease': 'prop',
    'n_std_thresh_stationary': 'std',
    'thresh_n_mult_nonstationary': 'mult',
    'sigmoid_slope_nonstationary': 'slope',
    'time_constant_s': 'tc',
    'freq_mask_smooth_hz': 'fsmooth',
    'time_mask_smooth_ms': 'tsmooth',
    'n_fft': 'nfft',
    'win_length': 'win',
    'hop_length': 'hop',
}
NOISE_ALIGNS_COLUMNS = {'sample_id', 'start', 'end'}


def check_params(params):
    unknown = set(params) - set(DEFAULTS) - {'stationary', 'noise_aligns'}
    if unknown:
        raise ValueError(f"Unknown noisereduce params: {sorted(unknown)}. "
                         f"Available: {['stationary', 'noise_aligns'] + list(DEFAULTS)}")
    stationary = params.get('stationary')
    if not isinstance(stationary, bool):
        raise ValueError(f"noisereduce needs stationary: true or false, got {stationary!r}")
    wrong_mode = set(params) & (NON_STATIONARY_ONLY if stationary else STATIONARY_ONLY)
    if wrong_mode:
        raise ValueError(f"noisereduce params {sorted(wrong_mode)} are not used with stationary: {str(stationary).lower()}")

    checked = {'stationary': stationary}
    noise_aligns = params.get('noise_aligns')
    if noise_aligns is not None:
        # the file may not exist yet (the dataset reader writes it), so it is read in load_model
        if not isinstance(noise_aligns, str) or not noise_aligns.endswith('.pkl'):
            raise ValueError(f"Invalid noisereduce noise_aligns: {noise_aligns!r}. Must be the path to a .pkl")
        checked['noise_aligns'] = noise_aligns
    for key, value in params.items():
        if key in ('stationary', 'noise_aligns') or value is None or value == DEFAULTS[key]:
            continue
        if key in INTEGER_PARAMS:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"Invalid noisereduce {key}: {value!r}. Must be a positive integer")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < math.inf:
            raise ValueError(f"Invalid noisereduce {key}: {value!r}. Must be a positive number")
        if key == 'prop_decrease' and value > 1:
            raise ValueError(f"Invalid noisereduce prop_decrease: {value!r}. Must be in (0, 1]")
        checked[key] = value
    return checked


def get_noise_aligns_name(noise_aligns):
    return Path(noise_aligns).stem


def get_subset_tag(**kwargs):
    mode = 'stat' if kwargs['stationary'] else 'nonstat'
    noise_tag = ''
    if kwargs.get('noise_aligns') is not None:
        noise_tag = 'noise' + re.sub(r'[^a-z0-9]', '', get_noise_aligns_name(kwargs['noise_aligns']).lower())
    return f'nr{mode}' + noise_tag + ''.join(f'{SUBSET_TAG_NAMES[key]}{kwargs[key]:g}' for key in sorted(kwargs)
                                             if key not in ('stationary', 'noise_aligns'))


def get_audios_dir_tag(**kwargs):
    mode = 'stationary' if kwargs['stationary'] else 'nonstationary'
    noise_tag = ''
    if kwargs.get('noise_aligns') is not None:
        noise_tag = f"-noise_{get_noise_aligns_name(kwargs['noise_aligns'])}"
    return f'-noisereduce_{mode}' + noise_tag + ''.join(f'-{key}_{kwargs[key]:g}' for key in sorted(kwargs)
                                                        if key not in ('stationary', 'noise_aligns'))


def load_model(params):
    if params.get('noise_aligns') is None:
        return None
    import pandas as pd

    noise_aligns_file = Path(params['noise_aligns'])
    if not noise_aligns_file.exists():
        raise FileNotFoundError(f"noisereduce noise_aligns not found: {noise_aligns_file}")
    aligns = pd.read_pickle(noise_aligns_file)
    missing = NOISE_ALIGNS_COLUMNS - set(aligns.columns)
    if missing:
        raise ValueError(f"noisereduce noise_aligns {noise_aligns_file} has no columns {sorted(missing)}")
    return {sample_id: list(zip(sample_aligns.start, sample_aligns.end))
            for sample_id, sample_aligns in aligns.groupby('sample_id')}


def get_noise_clip(audio, speech_intervals, sample_id, win_length):
    if speech_intervals is None:
        raise ValueError(f"noisereduce noise_aligns has no intervals for sample {sample_id}")
    is_noise = np.ones(len(audio), dtype=bool)
    for start, end in speech_intervals:
        is_noise[max(0, int(np.floor(start * SAMPLE_RATE))):max(0, int(np.ceil(end * SAMPLE_RATE)))] = False
    noise_clip = audio[is_noise]
    if len(noise_clip) < win_length:
        raise ValueError(f"noisereduce noise clip of sample {sample_id} too short: {len(noise_clip)} samples, "
                         f"less than one STFT window ({win_length})")
    return noise_clip


def denoise(model, normalized_file, output_file, params, float_output, indent, sample_id):
    import noisereduce
    import torch
    import torchaudio
    from src.utils import load_audio

    audio = load_audio(normalized_file, sample_rate=SAMPLE_RATE)
    reduce_params = {'n_fft': DEFAULTS['n_fft'], **{key: value for key, value in params.items() if key != 'noise_aligns'}}
    if model is not None:
        win_length = reduce_params.get('win_length') or reduce_params['n_fft']
        reduce_params['y_noise'] = get_noise_clip(audio, model.get(sample_id), sample_id, win_length)
    # chunk_size=None: with chunks, the result and the stationary noise statistics would depend on where chunks fall
    denoised = noisereduce.reduce_noise(y=audio, sr=SAMPLE_RATE, chunk_size=None, **reduce_params)
    save_params = {'encoding': 'PCM_F', 'bits_per_sample': 32} if float_output else {}
    torchaudio.save(output_file, torch.from_numpy(denoised).unsqueeze(0), SAMPLE_RATE, **save_params)
