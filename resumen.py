from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

MODELOS = {
    "es": "mrm8488/bert2bert_shared-spanish-finetuned-summarization",
    "en": "facebook/bart-large-cnn",
}

# para textos largos, se dividen 
def trocear(texto, palabras=280):
    frases = texto.replace("\n", " ").split(". ")
    trozos, actual = [], ""
    for frase in frases:
        if len(actual.split()) + len(frase.split()) > palabras:
            trozos.append(actual.strip())
            actual = frase
        else:
            actual += ". " + frase
    if actual.strip():
        trozos.append(actual.strip())
    return trozos


def resumir(texto, idioma="es"):
    modelo_id = MODELOS[idioma]
    tok = AutoTokenizer.from_pretrained(modelo_id)
    mod = AutoModelForSeq2SeqLM.from_pretrained(modelo_id, low_cpu_mem_usage=False)
    resumidor = pipeline("summarization", model=mod, tokenizer=tok)
    
    partes = [resumidor(t, max_length=160, min_length=45, do_sample=False)[0]["summary_text"]
              for t in trocear(texto)]
    return " ".join(partes)


if __name__ == "__main__":
    articulo = open("articulo.txt", encoding="utf-8").read()
    print(resumir(articulo, idioma="es"))