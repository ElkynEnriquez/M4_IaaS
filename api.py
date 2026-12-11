from fastapi import FastAPI, Response
from pydantic import BaseModel

from resumen import resumir
from voz import hablar

app = FastAPI(title="Resumen en audio")


class Entrada(BaseModel):
    texto: str
    idioma: str = "es"


@app.get("/health")
def salud():
    return {"estado": "ok"}


@app.post("/resumen")
def resumen(entrada: Entrada):
    return {"resumen": resumir(entrada.texto, entrada.idioma)}

@app.post("/audio")
def audio(entrada: Entrada):
    corto = resumir(entrada.texto, entrada.idioma)
    ruta = hablar(corto)
    with open(ruta, "rb") as f:
        datos = f.read()
    return Response(
        content=datos,
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="resumen.wav"'},
    )