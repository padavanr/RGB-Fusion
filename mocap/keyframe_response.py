"""Small offline model for whole-body timing, lift, balance and follow-through."""
import base64

import numpy as np


# Reproduce with tools/train_keyframe_dynamics.py --write.
_WEIGHTS = (
    'xLdONTo3WqvmMkw3q6sXtQSxgjJ4sDuzgTg5uxuq3rCtq/qpVbVgq+C0VTIdtN604rnvNC+5B62zMKg1jjRWtKGy97B0'
    'MiUy3bgctd0y+59DrhSxjCwGtCc15q07uPG4OLjlNSc0nR1sNKcwpTcyOU0kyDJHKqswKa9ILKCsV7GTqbmxCsBkOJyf'
    'VTF/o0Sk/bnhrwy0K7GpMEwxWbQ0HNOlqDI1NYs3OKnhsGq8jS8SI5MoUzOBMuerNDTXMZgp0DlBuTC1PrznKCi5QbAv'
    'NO4jf7j2tMq5XapkOIy8QTmyKo6ysbNuM9moxLTnseQd7LTVNG20zjb3LCct/LG5Niu5ojdzM3g7prRSNKs3cbKMslY2'
    'VDXnL0AwL70MLDC6s7UKMUowIjC7LYgy4bQcIwAroTQ7tKO3I7aUL2Q4Ja34L28zyClRt1MoaTHjMocuqK4BuW4uXbqA'
    'NJQmXyRYtnWrPylQrwSshCQQKceu2DHULPy2eCwANr8yKDESMRAwGa2wNqup+yyws7GupzXntNYdrrbbrXQ2p7RrOOwo'
    'oyoGuLcq6jMHsMWxxS5pLwGoi6xLtBW2rL0krpE2RyxvtegwxDQ4uvSulTOTsem14R9IM5I6pzT/tBW0fbfXKeYrabD5'
    'MIs02zQrsOs0zjQhMoYyOi36J/IuLiz3LYE4MrUvLKms3zI6L02w86GRszKokK+XsDUhhDeXJV2vtxFQIKC2j7MjJzS2'
    'MrIFtfGtqKhzuLwy8rWEvV6x5zAxLcc0Ur2lOLY23zvjO506vLBbtxW4kTUcNIauCTg4tkY8VbgHNIay3bIvuKWy76zH'
    'tM01Cy2Aqei0Dif3LM4wr7DAMKI0TrAYqbStyS0hMzauGy4MLp40LLOvMUMnryoSLj+y+bSTMDguYKbytVkwqK8IsTiq'
    'szjiNKmsZLSkq8MsrqnEL8SxM7Gir/0xCrgFrlkt1rMfK3utfDBhMPs0mC5OMLc0tLZFMAE0wCorrKQrB7UDrsa0cSV9'
    'uAkmXTSimd42jS6hryC4SImnsboktCw/iHIuHbFgrr+5vLTALoKmm7FiNOuliShcNymtDzRQtio4fxg7so41LAYSrgqw'
    '6DCqNKkx3qMaKVyoL7IEsIgksqqYp1eodaZoIK6qSTL0NDU0piyJt+oj8agvppcgrimgqSw1z6iao0uwBTSNM+WwxjAk'
    'LGcutjbgqQ=='
)


def _decode(payload):
    flat = np.frombuffer(base64.b64decode(payload, validate=True), dtype='<f2').astype(float)
    return tuple(block.reshape(shape) for block, shape in zip(
        np.split(flat, (96,112,368,384,448)), ((16,6),16,(16,16),16,(4,16),4)))


def _infer(inputs, params):
    a,b,c,d,e,f = params
    x = np.tanh((2.*np.clip(inputs,0.,1.)-1.) @ a.T+b)
    y = np.tanh(x @ c.T+d)
    return np.clip(y @ e.T+f,0.,1.)


def predict(features):
    """One row per transition. Distances are normalized to the character."""
    return _infer(np.asarray(features, float), _decode(_WEIGHTS))
