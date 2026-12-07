"""HealthLens AI 2.2 — fictional examples only."""
import os
import re
import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
from engine import HealthLens,MODELS,TOPICS
from care import contextual_information, EXTRA_ALERT, _norm, EMERGENCY_HTML, OTC_LIBRARY

ENGINE=HealthLens()
METRICS,MATRICES=ENGINE.benchmark()
DISCLAIMER='**Educational prototype only / Solo demostración educativa.** Use fictional stories only. No diagnosis, medical risk score, triage or treatment. A missed warning never means safety. / No es diagnóstico ni triaje; una alerta ausente no significa seguridad.'

def analyze(text,model):
    hit = re.search(EXTRA_ALERT, _norm(text))
    r = {'state':'warning','reason':'Additional explicit warning phrase / Frase de alerta adicional: '+hit.group(0)} if hit else ENGINE.analyze(text,model)
    if r['state']=='warning':
        return '## ⚠ Explicit warning phrase / Frase de alerta\n'+r['reason']+'\n\nThe classifier was bypassed. If this is a real emergency, contact local emergency services. This check is incomplete.',r
    if r['state']=='abstain':
        return '## No classification / Sin clasificación\n'+r['reason']+'\n\nNot a safety clearance / No garantiza seguridad.',r
    return '## '+r['label']+'\n**Language topic only / Solo categoría textual**\n\nNearest fictional example: '+r['nearest']+'\n\nShared features: '+', '.join(r['terms'])+'\n\nCosine similarity: '+str(r['similarity'])+' (not medical probability).',r

def analyze_with_resources(text, model):
    summary, result = analyze(text, model)
    return summary, result, contextual_information(text, result)

def dashboard(model):
    fig,ax=plt.subplots(figsize=(7,5)); mat=MATRICES[model]
    im=ax.imshow(mat,cmap='Blues'); ax.set_xticks(range(7),TOPICS,rotation=45,ha='right'); ax.set_yticks(range(7),TOPICS)
    for i in range(7):
        for j in range(7): ax.text(j,i,mat[i][j],ha='center',va='center',color='white' if mat[i][j]>4 else '#152b43')
    ax.set(xlabel='Predicted topic',ylabel='Expected topic',title=model+' | synthetic holdout'); fig.tight_layout(); plt.close(fig); return fig

def build():
    with gr.Blocks(title='HealthLens AI 2.2',analytics_enabled=False) as demo:
        gr.HTML('<div style="background:#102e43;color:white;padding:24px;border-radius:16px"><small style="color:#cce7f0">HCC · ITAI 2372 · FINAL SHOWCASE</small><h1 style="color:white;margin:8px 0">HealthLens AI 2.2</h1><p style="color:#e0f2fe">Explainable bilingual NLP | Three models · Seven text topics · One transparent workflow</p></div>')
        gr.Markdown(DISCLAIMER)
        gr.HTML(EMERGENCY_HTML)
        with gr.Tab('Analyze / Analizar'):
            with gr.Row():
                with gr.Column():
                    model=gr.Dropdown(MODELS,value=MODELS[0],label='AI model / Modelo')
                    text=gr.Textbox(label='Fictional scenario / Escenario ficticio',lines=4,max_length=1000)
                    button=gr.Button('Analyze / Analizar',variant='primary')
                    gr.Examples([['My wrist has an itchy patch of red skin'],['Me duele la rodilla al subir escaleras'],['Me duele el hombro'],['Tengo acidez después de cenar'],['I cannot breathe'],['My favorite movie is funny']],inputs=text)
                with gr.Column():
                    out=gr.Markdown('## Ready / Listo')
                    care=gr.Markdown('### Contextual care resources / Recursos según el texto')
                    with gr.Accordion('Technical explanation / Explicación técnica', open=False):
                        details=gr.JSON(label='Transparent output / Explicación')
            button.click(analyze_with_resources,[text,model],[out,details,care]); text.submit(analyze_with_resources,[text,model],[out,details,care])
        with gr.Tab('Medication education / Medicamentos'):
            gr.Markdown(OTC_LIBRARY)
        with gr.Tab('Evaluation / Evaluación'):
            gr.Markdown('## Fixed synthetic holdout\n112 training examples · 56 held-out examples · 7 topics · 2 languages. Raw accuracy/F1 exclude the warning/abstention gate; coverage and end-to-end include it. Not clinical validation.')
            gr.Dataframe(pd.DataFrame(METRICS),interactive=False)
            choice=gr.Dropdown(MODELS,value=MODELS[0],label='Confusion matrix model'); plot=gr.Plot(dashboard(MODELS[0])); choice.change(dashboard,choice,plot)
        with gr.Tab('About / Acerca de'):
            gr.Markdown('## Responsible AI\nTF-IDF + cosine, logistic regression and Naive Bayes. Synthetic English/Spanish dataset. Explicit warning phrase gate before models; conservative false positives are possible. No patient records, no external model API, no clinical validation. Shared terms explain a nearest example, not LR/NB decision causality. Hosting services may log requests. No personal information.\n\nJosé Miguel Tuozzo Izaguirre · HCC · ITAI 2372')
    return demo

if __name__=='__main__':
    build().launch(server_name=os.getenv('HOST','127.0.0.1'),server_port=int(os.getenv('PORT','7860')),share=False,show_error=False)
