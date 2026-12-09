import copy
import tempfile
import zipfile
from pathlib import Path
import torch

if 'effb3_model' in globals():
    model_for_export = copy.deepcopy(effb3_model).cpu().float().eval()
else:
    import segmentation_models_pytorch as smp
    root = Path('/kaggle/input')
    matches = [p.parent for p in root.rglob('data.pkl')
               if p.parent.name == 'exp11_effb3_unet_best']
    files = list(root.rglob('exp11_effb3_unet_best.pt'))
    if matches:
        with tempfile.TemporaryDirectory() as tmp:
            folder = matches[0]
            path = Path(tmp) / 'checkpoint.pt'
            with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as z:
                for f in sorted(folder.rglob('*')):
                    if f.is_file():
                        z.write(f, arcname=f'{folder.name}/{f.relative_to(folder).as_posix()}')
            state = torch.load(path, map_location='cpu', weights_only=True)
    elif files:
        state = torch.load(files[0], map_location='cpu', weights_only=True)
    else:
        raise FileNotFoundError('Attach the exp11-effb3-unet-bestfinal Kaggle dataset.')
    for key in ('model_state_dict', 'state_dict'):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    state = {(k[7:] if k.startswith('module.') else k): v
             for k,v in state.items() if torch.is_tensor(v)}
    model_for_export = smp.Unet(encoder_name='efficientnet-b3', encoder_weights=None,
                               in_channels=1, classes=4, activation=None)
    model_for_export.load_state_dict(state, strict=True)
    model_for_export = model_for_export.cpu().float().eval()

torch.set_num_threads(2)
example = torch.rand(1,1,128,800)*2-1
with torch.inference_mode():
    expected = model_for_export(example)
    traced = torch.jit.trace(model_for_export, example)
    traced = torch.jit.freeze(traced)
    assert expected.shape == (1,4,128,800)
    torch.testing.assert_close(traced(example), expected, rtol=1e-3, atol=1e-4)
    output = '/kaggle/working/surfaceguard_b3.pt'
    traced.save(output)
    restored = torch.jit.load(output, map_location='cpu').eval()
    torch.testing.assert_close(restored(example), expected, rtol=1e-3, atol=1e-4)
print('Export verified:', output)
print('Torch version:', torch.__version__)
print('Size MB:', round(Path(output).stat().st_size/1e6,2))
