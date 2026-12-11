import scipy.io.wavfile as wavfile
import torch
from transformers import AutoTokenizer, VitsModel

MODELO = "facebook/mms-tts-spa"

tokenizer = AutoTokenizer.from_pretrained(MODELO)
modelo = VitsModel.from_pretrained(MODELO)


def hablar(texto, salida="resumen.wav"):
    entradas = tokenizer(texto, return_tensors="pt")
    with torch.no_grad():
        onda = modelo(**entradas).waveform
    wavfile.write(salida, rate=modelo.config.sampling_rate, data=onda.squeeze().numpy())
    return salida


if __name__ == "__main__":
    print(hablar(open("resumen.txt", encoding="utf-8").read()))