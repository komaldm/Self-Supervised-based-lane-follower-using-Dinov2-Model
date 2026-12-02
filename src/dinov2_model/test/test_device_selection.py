import pytest

from dinov2_model.lane_common import Dinov2Extractor


def test_explicit_cuda_does_not_silently_run_on_cpu(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA requested but unavailable'):
        Dinov2Extractor('no_download_needed', device='cuda')


@pytest.mark.parametrize('device,amp,match', [('gpu',False,'device'),('cpu','yes','boolean')])
def test_invalid_runtime_selection_is_rejected(device,amp,match):
    with pytest.raises(ValueError,match=match):
        Dinov2Extractor('no_download_needed',device=device,use_amp=amp)


def test_cuda_graph_rejects_cpu_or_mixed_precision_before_model_loading(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    for kwargs in ({'device': 'cpu'}, {'device': 'cuda', 'use_amp': True}):
        with pytest.raises(ValueError, match='CUDA FP32'):
            Dinov2Extractor('no_download_needed', use_cuda_graph=True, **kwargs)
    with pytest.raises(ValueError, match='boolean'):
        Dinov2Extractor('no_download_needed', use_cuda_graph='yes')
