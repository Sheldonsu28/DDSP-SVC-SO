import os
from pathlib import Path
import torch
import librosa
import argparse
import numpy as np
import soundfile as sf
import hashlib
from ast import literal_eval
from slicer import Slicer
from ddsp.vocoder import F0_Extractor, Volume_Extractor, Units_Encoder
from ddsp.core import upsample
from reflow.vocoder import load_model_vocoder
from tqdm import tqdm
from logger import utils
from frontend import apply_overrides, auxiliary_encoders, load_frontend, load_indexes, retrieve

def check_args(ddsp_args, diff_args):
    if ddsp_args.data.sampling_rate != diff_args.data.sampling_rate:
        print("Unmatch data.sampling_rate!")
        return False
    if ddsp_args.data.block_size != diff_args.data.block_size:
        print("Unmatch data.block_size!")
        return False
    if ddsp_args.data.encoder != diff_args.data.encoder:
        print("Unmatch data.encoder!")
        return False
    return True
    
def parse_args(args=None, namespace=None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model_ckpt",
        type=str,
        default=None,
        help="model checkpoint or directory; defaults to frontend.base_checkpoint or env.expdir in --config",
    )
    parser.add_argument('--model_step', type=int, default=None,
                        help='Checkpoint step in the configured model directory; defaults to the latest numbered checkpoint')
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default=None,
        required=False,
        help="cpu or cuda, auto if not set")
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        required=True,
        help="path to the input audio file",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        required=True,
        help="path to the output audio file",
    )
    parser.add_argument(
        "-id",
        "--spk_id",
        type=str,
        required=False,
        default=1,
        help="speaker id (for multi-speaker model) | default: 1",
    )
    parser.add_argument(
        "-mix",
        "--spk_mix_dict",
        type=str,
        required=False,
        default="None",
        help="mix-speaker dictionary (for multi-speaker model) | default: None",
    )
    parser.add_argument(
        "-k",
        "--key",
        type=str,
        required=False,
        default=0,
        help="key changed (number of semitones) | default: 0",
    )
    parser.add_argument(
        "-f",
        "--formant_shift_key",
        type=str,
        required=False,
        default=0,
        help="formant changed (number of semitones) , only for pitch-augmented model| default: 0",
    )
    parser.add_argument(
        "-v",
        "--vocal_register_shift_key",
        type=str,
        required=False,
        default=0,
        help="vocal register changed (number of semitones) , only for pc-type vocoder| default: 0",
    )
    parser.add_argument(
        "-pe",
        "--pitch_extractor",
        type=str,
        required=False,
        default='rmvpe',
        help="pitch extrator type: parselmouth, dio, harvest, crepe, fcpe, rmvpe (default)",
    )
    parser.add_argument(
        "-fmin",
        "--f0_min",
        type=str,
        required=False,
        default=50,
        help="min f0 (Hz) | default: 50",
    )
    parser.add_argument(
        "-fmax",
        "--f0_max",
        type=str,
        required=False,
        default=1100,
        help="max f0 (Hz) | default: 1100",
    )
    parser.add_argument(
        "-th",
        "--threshold",
        type=str,
        required=False,
        default=-60,
        help="response threshold (dB) | default: -60",
    )
    parser.add_argument(
        "-step",
        "--infer_step",
        type=str,
        required=False,
        default='auto',
        help="sample steps | default: auto",
    )
    parser.add_argument(
        "-method",
        "--method",
        type=str,
        required=False,
        default='auto',
        help="euler or rk4 | default: auto",
    )
    parser.add_argument(
        "-ts",
        "--t_start",
        type=str,
        required=False,
        default='auto',
        help="t_start | default: auto",
    )
    parser.add_argument('-c', '--config', default=None,
                        help='Configuration for the model directory, frontend settings and speaker means')
    parser.add_argument('--frontend_checkpoint', default=None)
    parser.add_argument('--speaker_embedding', default=None,
                        help='Optional mean file/directory override; defaults to data.train_path/speaker_means/<spk_id>.npy')
    parser.add_argument('--index_dir', default=None)
    parser.add_argument('--contentvec_index', default=None)
    parser.add_argument('--hubert_index', default=None)
    parser.add_argument('--whisper_index', default=None)
    parser.add_argument('--no_frontend', action='store_true')
    parser.add_argument('-fr', '--f_retrieve', type=float, default=0.0,
                        help='Positive values enable the source retrieval distribution mapping; default off')
    return parser.parse_args(args=args, namespace=namespace)


def resolve_checkpoint(path, step=None):
    """Use an explicit checkpoint, a requested step, or the latest numeric step."""
    path = Path(path)
    if path.suffix == '.pt':
        return path
    if step is not None:
        return path / f'model_{step}.pt'
    checkpoints = [
        (int(checkpoint.stem[6:]), checkpoint)
        for checkpoint in path.glob('model_*.pt')
        if checkpoint.is_file() and checkpoint.stem[6:].isdigit()
    ]
    if not checkpoints:
        raise FileNotFoundError(f'No model_<step>.pt checkpoints found in {path}')
    return max(checkpoints, key=lambda item: item[0])[1]


def load_inference_model(command, device):
    """Resolve model and frontend resources from the supplied config and CLI."""
    config = utils.load_config(command.config) if command.config else None
    frontend_args = (config or {}).get('frontend') or {}
    env = (config or {}).get('env') or {}
    model_dir = frontend_args.get('base_checkpoint') or env.get('expdir')
    model_path = command.model_ckpt or model_dir
    if not model_path:
        raise ValueError('Supply --config with env.expdir, or --model_ckpt')
    checkpoint = resolve_checkpoint(model_path, command.model_step)
    model, vocoder, args = load_model_vocoder(str(checkpoint), device=device)

    if config is not None:
        args['frontend'] = frontend_args
        train_path = (config.get('data') or {}).get('train_path')
        if train_path:
            args['data']['train_path'] = train_path
    else:
        env = args.get('env') or {}

    frontend_settings = apply_overrides(args, command)
    if frontend_settings.get('enabled'):
        frontend_checkpoint = frontend_settings.get('checkpoint') or env.get('style_dir')
        if not frontend_checkpoint:
            raise ValueError('Set frontend.checkpoint or env.style_dir for frontend inference')
        frontend_settings['checkpoint'] = str(resolve_checkpoint(frontend_checkpoint))
    return model, vocoder, args, frontend_settings


def load_speaker_embedding(path, speaker_id, device="cpu", train_path=None):
    """Load an override or the selected speaker's mean under the training path."""
    if not path:
        if not train_path:
            raise ValueError("Frontend inference requires data.train_path or a speaker_embedding override")
        path = Path(train_path) / "speaker_means" / f"{speaker_id}.npy"
    path = Path(path)
    if path.is_dir():
        path = path / f"{speaker_id}.npy"
    return torch.from_numpy(np.load(path)).float().to(device).squeeze()


def split(audio, sample_rate, hop_size, db_thresh = -40, min_len = 5000):
    slicer = Slicer(
                sr=sample_rate,
                threshold=db_thresh,
                min_length=min_len)       
    chunks = dict(slicer.slice(audio))
    result = []
    for k, v in chunks.items():
        tag = v["split_time"].split(",")
        if tag[0] != tag[1]:
            start_frame = int(int(tag[0]) // hop_size)
            end_frame = int(int(tag[1]) // hop_size)
            if end_frame > start_frame:
                result.append((
                        start_frame, 
                        audio[int(start_frame * hop_size) : int(end_frame * hop_size)]))
    return result


def cross_fade(a: np.ndarray, b: np.ndarray, idx: int):
    result = np.zeros(idx + b.shape[0])
    fade_len = a.shape[0] - idx
    np.copyto(dst=result[:idx], src=a[:idx])
    k = np.linspace(0, 1.0, num=fade_len, endpoint=True)
    result[idx: a.shape[0]] = (1 - k) * a[idx:] + k * b[: fade_len]
    np.copyto(dst=result[a.shape[0]:], src=b[fade_len:])
    return result


if __name__ == '__main__':
    # parse commands
    cmd = parse_args()
    
    #device = 'cpu' 
    device = cmd.device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # load reflow model
    model, vocoder, args, frontend_settings = load_inference_model(cmd, device)
    train_path = args.data.train_path
    use_frontend = bool(frontend_settings.get('enabled'))
    style_model = None
    speaker_embedding = None
    auxiliary = None
    if use_frontend:
        if not frontend_settings.get('checkpoint'):
            raise ValueError('Frontend inference requires a frontend checkpoint in config/CLI')
        style_model = load_frontend(frontend_settings['checkpoint'], device,
                                    frontend_settings.get('model'))
        speaker_embedding = load_speaker_embedding(frontend_settings.get('speaker_embedding'),
                                                   int(cmd.spk_id), device, train_path=train_path)
        auxiliary = auxiliary_encoders(args, device)
    indexes = load_indexes(frontend_settings, int(cmd.spk_id)) if cmd.f_retrieve > 0 else None

    
    # load input
    audio, sample_rate = librosa.load(cmd.input, sr=None)
    if len(audio.shape) > 1:
        audio = librosa.to_mono(audio)
    hop_size = args.data.block_size * sample_rate / args.data.sampling_rate
    win_size = args.data.volume_smooth_size * sample_rate / args.data.sampling_rate

    # get MD5 hash from wav file
    md5_hash = ""
    with open(cmd.input, 'rb') as f:
        data = f.read()
        md5_hash = hashlib.md5(data).hexdigest()
        print("MD5: " + md5_hash)
    
    cache_dir_path = os.path.join(os.path.dirname(__file__), "cache")
    cache_file_path = os.path.join(cache_dir_path, f"{cmd.pitch_extractor}_{hop_size}_{cmd.f0_min}_{cmd.f0_max}_{md5_hash}.npy")
    
    is_cache_available = os.path.exists(cache_file_path)
    if is_cache_available:
        # f0 cache load
        print('Loading pitch curves for input audio from cache directory...')
        f0 = np.load(cache_file_path, allow_pickle=False)
    else:
        # extract f0
        print('Pitch extractor type: ' + cmd.pitch_extractor)
        pitch_extractor = F0_Extractor(
                            cmd.pitch_extractor, 
                            sample_rate, 
                            hop_size, 
                            float(cmd.f0_min), 
                            float(cmd.f0_max))
        print('Extracting the pitch curve of the input audio...')
        f0 = pitch_extractor.extract(audio, uv_interp = True, device = device)
        
        # f0 cache save
        os.makedirs(cache_dir_path, exist_ok=True)
        np.save(cache_file_path, f0, allow_pickle=False)
    
    f0 = torch.from_numpy(f0).float().to(device).unsqueeze(-1).unsqueeze(0)
    
    # key change
    f0 = f0 * 2 ** (float(cmd.key) / 12)
    
    # formant change
    formant_shift_key = torch.from_numpy(np.array([[float(cmd.formant_shift_key)]])).float().to(device)
    
    # vocal register change
    if vocoder.vocoder.h.pc_aug:
        vocal_register_factor = 2 ** (float(cmd.vocal_register_shift_key) / 12)
    else:
        print('Vocal register shift is not supported for current vocoder!')
        vocal_register_factor = 1
    
    # extract volume 
    print('Extracting the volume envelope of the input audio...')
    volume_extractor = Volume_Extractor(hop_size, win_size)
    volume = volume_extractor.extract(audio)
    mask = (volume > 10 ** (float(cmd.threshold) / 20)).astype('float')
    mask = torch.from_numpy(mask).float().to(device).unsqueeze(-1).unsqueeze(0)
    mask = upsample(mask, args.data.block_size).squeeze(-1)
    volume = torch.from_numpy(volume).float().to(device).unsqueeze(-1).unsqueeze(0)
    
    # load units encoder
    if args.data.encoder == 'cnhubertsoftfish':
        cnhubertsoft_gate = args.data.cnhubertsoft_gate
    else:
        cnhubertsoft_gate = 10
    units_encoder = Units_Encoder(
                        args.data.encoder, 
                        args.data.encoder_ckpt, 
                        args.data.encoder_sample_rate, 
                        args.data.encoder_hop_size,
                        cnhubertsoft_gate=cnhubertsoft_gate,
                        device = device)
                            
    # speaker id or mix-speaker dictionary
    spk_mix_dict = literal_eval(cmd.spk_mix_dict)
    spk_id = torch.LongTensor(np.array([[int(cmd.spk_id)]])).to(device)
    if spk_mix_dict is not None:
        print('Mix-speaker mode')
    else:
        print('Speaker ID: '+ str(int(cmd.spk_id)))
    
    # sampling method    
    if cmd.method == 'auto':
        method = args.infer.method
    else:
        method = cmd.method
        
    # infer step
    if cmd.infer_step == 'auto':
        infer_step = args.infer.infer_step
    else:
        infer_step = int(cmd.infer_step)
    
    # t_start
    if cmd.t_start == 'auto':
        if args.model.t_start is not None:
            t_start = float(args.model.t_start)
        else:
            t_start = 0.0
    else:
        t_start = float(cmd.t_start)
        if args.model.t_start is not None and t_start < args.model.t_start:
            t_start = args.model.t_start
            
    if infer_step > 0:
        print('Sampling method: '+ method)
        print('infer step: '+ str(infer_step))
        print('t_start: '+ str(t_start))
    elif infer_step < 0:
        print('infer step cannot be negative!')
        exit(0)
    
    # forward and save the output
    result = np.zeros(0)
    current_length = 0
    segments = split(audio, sample_rate, hop_size)
    print('Cut the input audio into ' + str(len(segments)) + ' slices')
    with torch.no_grad():
        for segment in tqdm(segments):
            start_frame = segment[0]
            seg_input = torch.from_numpy(segment[1]).float().unsqueeze(0).to(device)
            seg_units = units_encoder.encode(seg_input, sample_rate, hop_size)
            seg_f0 = f0[:, start_frame : start_frame + seg_units.size(1), :]
            seg_volume = volume[:, start_frame : start_frame + seg_units.size(1), :]
            predicted_formant = 0
            if use_frontend:
                whisper_units = auxiliary[0].encode(seg_input, sample_rate, hop_size)
                hubert_units = auxiliary[1].encode(seg_input, sample_rate, hop_size)
                if indexes:
                    seg_units = retrieve(seg_units, indexes['units'], 6)
                    hubert_units = retrieve(hubert_units, indexes['hubert_units'], 6)
                    whisper_units = retrieve(whisper_units, indexes['whisper_units'], 4)
                outputs = style_model(seg_units, whisper_units, hubert_units, speaker_embedding,
                                      None, seg_f0, seg_volume, infer=True, noise_fac=0.0, alpha=1.0)
                seg_units, predicted_formant = outputs[0], outputs[10]
            elif indexes:
                seg_units = retrieve(seg_units, indexes['units'], 4)

            seg_mel = model(
                    seg_units, 
                    seg_f0 / vocal_register_factor, 
                    seg_volume, 
                    spk_id = spk_id, 
                    spk_mix_dict = spk_mix_dict,
                    aug_shift = formant_shift_key + predicted_formant,
                    vocoder=vocoder,
                    infer_step=infer_step, 
                    method=method,
                    t_start=t_start)
            seg_output = vocoder.infer(seg_mel, seg_f0)
            seg_output *= mask[:, start_frame * args.data.block_size : (start_frame + seg_units.size(1)) * args.data.block_size]
            seg_output = seg_output.squeeze().cpu().numpy()
            
            silent_length = round(start_frame * args.data.block_size) - current_length
            if silent_length >= 0:
                result = np.append(result, np.zeros(silent_length))
                result = np.append(result, seg_output)
            else:
                result = cross_fade(result, seg_output, current_length + silent_length)
            current_length = current_length + silent_length + len(seg_output)
        sf.write(cmd.output, result, args.data.sampling_rate)
