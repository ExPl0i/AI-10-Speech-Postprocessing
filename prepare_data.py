"""Подготовка к занятию «Постобработка текста» (запускать на компьютере с интернетом).

1. Сохраняет модель cointegrated/rubert-tiny2 (около 120 МБ) в папку models/rubert-tiny2,
   чтобы задание П3 работало в аудитории без интернета.
2. Пересобирает запасной набор data/asr_reserve.csv: 40 фраз водителя из data/phrases.csv
   озвучиваются синтезатором Piper двумя голосами (irina, denis), к каждой записи добавляется
   версия с шумом двигателя (отношение сигнал/шум 5 дБ), и все записи распознает Vosk
   (vosk-model-small-ru-0.22, как в части 2Р). Готовый файл уже лежит в репозитории;
   пересобирать его нужно, только если вы изменили фразы.
3. С ключом --group распознает записи группы из data/phrases_group/<ученик>/<имя>.wav
   (рядом с каждой записью лежит <имя>.txt – как фраза пишется: с цифрами, заглавными
   буквами и знаками препинания) и сохраняет data/asr_group.csv. Записи группы –
   персональные данные: файл asr_group.csv не выкладывается в публичный репозиторий.

Запуск:
    pip install transformers piper-tts==1.3.0 vosk==0.3.45
    python prepare_data.py            # модель rubert-tiny2 и запасной набор
    python prepare_data.py --group    # плюс распознавание записей группы
"""
import csv
import json
import os
import sys
import urllib.request
import wave
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA, MODELS = HERE / 'data', HERE / 'models'
BERT_NAME = 'cointegrated/rubert-tiny2'
VOICES = ['irina', 'denis']
PIPER_URL = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/{v}/medium/ru_RU-{v}-medium.onnx'
VOSK_URL = 'https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip'
SR = 16000


def save_bert():
    from transformers import AutoModel, AutoTokenizer
    target = MODELS / 'rubert-tiny2'
    if (target / 'config.json').exists():
        print('уже есть:', target)
        return
    print('скачиваю', BERT_NAME)
    AutoTokenizer.from_pretrained(BERT_NAME).save_pretrained(target)
    AutoModel.from_pretrained(BERT_NAME).save_pretrained(target)
    size = sum(f.stat().st_size for f in target.rglob('*') if f.is_file())
    print(f'готово: {target} ({size / 2**20:.0f} МБ)')


def read_wav(path_or_file):
    """WAV в массив float32 от −1 до 1, моно, 16 000 Гц."""
    with wave.open(path_or_file, 'rb') as f:
        sr, ch, width, n = f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes()
        raw = f.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    x = (x - 128) / 128 if width == 1 else x / float(2 ** (8 * width - 1))
    x = x.reshape(-1, ch).mean(axis=1)
    if sr != SR:
        x = np.interp(np.arange(int(len(x) * SR / sr)) * sr / SR, np.arange(len(x)), x).astype(np.float32)
    return x


def engine_noise(n, rng, rpm=2400):
    """Шум двигателя из частей 1З и 2Р: гармоники частоты вспышек и низкочастотный гул."""
    t = np.arange(n) / SR
    f0 = rpm / 60 * 2
    x = sum(np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 2 * np.pi)) / k for k in range(1, 8))
    rumble = np.cumsum(rng.normal(size=n))
    rumble -= np.convolve(rumble, np.ones(400) / 400, mode='same')
    x = x / x.std() + 0.7 * rumble / rumble.std()
    return x / x.std()


def add_noise(x, snr_db, rng):
    noise = engine_noise(len(x), rng)
    k = np.sqrt(np.mean(x ** 2) / (np.mean(noise ** 2) * 10 ** (snr_db / 10)))
    return (x + k * noise).astype(np.float32)


def vosk_model():
    from vosk import Model, SetLogLevel
    SetLogLevel(-1)
    folder = MODELS / 'vosk-model-small-ru-0.22'
    if not folder.exists():
        MODELS.mkdir(exist_ok=True)
        print('скачиваю модель Vosk (45 МБ) ...')
        urllib.request.urlretrieve(VOSK_URL, MODELS / 'vosk.zip')
        zipfile.ZipFile(MODELS / 'vosk.zip').extractall(MODELS)
    # Vosk на Windows не открывает модель по пути с русскими буквами («10 класс»),
    # поэтому переходим в папку скрипта и передаем относительный путь из латинских букв
    os.chdir(HERE)
    return Model('models/vosk-model-small-ru-0.22')


def vosk_transcribe(model, x):
    from vosk import KaldiRecognizer
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
    rec = KaldiRecognizer(model, SR)
    for s in range(0, len(pcm), 8000):
        rec.AcceptWaveform(pcm[s:s + 8000])
    return json.loads(rec.FinalResult())['text']


def build_reserve():
    import io
    from piper import PiperVoice
    with open(DATA / 'phrases.csv', encoding='utf-8') as f:
        phrases = list(csv.DictReader(f))
    model = vosk_model()
    rows = []
    for v in VOICES:
        onnx = MODELS / f'ru_RU-{v}-medium.onnx'
        for suffix in ('', '.json'):
            if not Path(str(onnx) + suffix).exists():
                MODELS.mkdir(exist_ok=True)
                print('скачиваю', onnx.name + suffix)
                urllib.request.urlretrieve(PIPER_URL.format(v=v) + suffix, str(onnx) + suffix)
        voice = PiperVoice.load(str(onnx))
        rng = np.random.default_rng(42)
        for k, p in enumerate(phrases):
            buf = io.BytesIO()
            with wave.open(buf, 'wb') as f:
                if hasattr(voice, 'synthesize_wav'):
                    voice.synthesize_wav(p['spoken'], f)
                else:   # piper-tts до версии 1.3
                    voice.synthesize(p['spoken'], f)
            buf.seek(0)
            x = read_wav(buf)
            for cond, signal in (('чисто', x), ('шум', add_noise(x, 5, rng))):
                rows.append({'id': k, 'voice': v, 'cond': cond, 'text': p['text'], 'spoken': p['spoken'],
                             'asr': vosk_transcribe(model, signal)})
        print(f'голос {v}: распознано {2 * len(phrases)} записей')
    with open(DATA / 'asr_reserve.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'voice', 'cond', 'text', 'spoken', 'asr'])
        writer.writeheader()
        writer.writerows(rows)
    print('сохранено:', DATA / 'asr_reserve.csv', len(rows), 'строк')


def build_group():
    model = vosk_model()
    rows = []
    for wav in sorted((DATA / 'phrases_group').glob('*/*.wav')):
        txt = wav.with_suffix('.txt')
        if not txt.exists():
            print('нет расшифровки:', wav)
            continue
        text = ' '.join(txt.read_text(encoding='utf-8').split())
        rows.append({'id': wav.stem, 'voice': wav.parent.name, 'cond': 'чисто', 'text': text, 'spoken': '',
                     'asr': vosk_transcribe(model, read_wav(str(wav)))})
    if not rows:
        raise SystemExit('записей не найдено: положите их в data/phrases_group/<ученик>/<имя>.wav и <имя>.txt')
    with open(DATA / 'asr_group.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'voice', 'cond', 'text', 'spoken', 'asr'])
        writer.writeheader()
        writer.writerows(rows)
    print('сохранено:', DATA / 'asr_group.csv', len(rows), 'строк')


if __name__ == '__main__':
    save_bert()
    build_reserve()
    if '--group' in sys.argv:
        build_group()
