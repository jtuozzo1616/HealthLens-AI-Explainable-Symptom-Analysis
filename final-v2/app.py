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


# Presentation-only design system; no changes to inference or medical content.
CSS = """
.gradio-container {max-width: 1320px !important; margin: 0 auto !important; padding: 20px 24px 32px !important;}
#hl-hero .hl-banner {background:linear-gradient(115deg,#102b42,#144b60 70%,#176b73);border-radius:20px;padding:30px 34px;color:#fff;position:relative;overflow:hidden;}
#hl-hero .hl-banner * {color:#fff !important;}
#hl-hero .hl-eyebrow {font-size:11px;letter-spacing:.13em;font-weight:700;color:#b8e8ee !important;}
#hl-hero .hl-brand {display:flex;align-items:center;gap:14px;margin:12px 0 5px;}
#hl-hero .hl-mark {display:flex;align-items:center;justify-content:center;width:46px;height:46px;background:#fff2;border:1px solid #ffffff55;border-radius:13px;flex-shrink:0;}
#hl-hero h1 {font-size:clamp(28px,4vw,42px) !important;line-height:1.12 !important;margin:0 !important;font-weight:760 !important;letter-spacing:-.035em;}
#hl-hero .hl-desc {font-size:15px;line-height:1.55;max-width:780px;color:#e5f4f6 !important;margin:10px 0 0;}
#hl-hero .hl-metrics {display:flex;flex-wrap:wrap;gap:9px;margin-top:22px;}
#hl-hero .hl-metrics span {border:1px solid #ffffff38;background:#ffffff12;border-radius:8px;padding:7px 11px;font-size:12px;font-weight:600;}
#hl-disclaimer {border-left:3px solid #b88628;padding:8px 14px !important;margin:4px 0;border-radius:6px;}
#hl-disclaimer p {font-size:13px !important;line-height:1.6;margin:0;}
#hl-emergency {margin-bottom:8px;}
#hl-emergency a[href="tel:911"] {min-height:42px;box-sizing:border-box;}
#hl-emergency a:focus-visible {outline:3px solid #1d4ed8;outline-offset:3px;}
#hl-workspace {gap:18px !important;align-items:flex-start !important;}
.hl-panel {border:1px solid var(--border-color-primary) !important;border-radius:16px !important;padding:19px !important;box-shadow:0 3px 14px #102b420a !important;background:var(--block-background-fill) !important;min-width:0;}
.hl-panel h2 {font-size:21px !important;letter-spacing:-.025em;}
.hl-panel h3 {font-size:17px !important;}
.hl-panel p,.hl-panel li {line-height:1.65;}
#hl-result {border-radius:12px;border:1px solid var(--border-color-primary);padding:14px !important;}
#hl-care {border-left:3px solid #248b91;border-radius:6px;padding:14px !important;}
#hl-analyze {background:#116b74 !important;border:1px solid #116b74 !important;color:white !important;font-weight:700 !important;min-height:46px;}
#hl-analyze:hover {background:#0b535b !important;}
#hl-clear {min-height:46px;}
#hl-examples {margin-top:8px;}
#hl-library table {width:100% !important;border-collapse:collapse !important;}
#hl-library th,#hl-library td {padding:12px !important;text-align:left;border-color:var(--border-color-primary) !important;}
#hl-library th {background:var(--background-fill-secondary) !important;}
#hl-evaluation {margin-top:10px;}
#hl-footer {border-top:1px solid var(--border-color-primary);margin-top:20px;padding-top:14px;text-align:center;font-size:12px;line-height:1.7;color:var(--body-text-color-subdued);}
@media(max-width:700px){
 .gradio-container {padding:12px !important;}
 #hl-hero .hl-banner {padding:22px 18px;border-radius:15px;}
 #hl-hero .hl-mark {width:38px;height:38px;}
 .hl-panel {padding:13px !important;}
 #hl-workspace {gap:10px !important;}
 #hl-library {overflow-x:auto;}
}
"""

HERO = """<header class="hl-banner">
<div class="hl-eyebrow">HOUSTON COMMUNITY COLLEGE · ITAI 2372 · FINAL SHOWCASE</div>
<div class="hl-brand"><span class="hl-mark" aria-hidden="true"><svg width="30" height="30" viewBox="0 0 32 32" fill="none"><path d="M2 16h7l4-9 6 18 4-9h7" stroke="white" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg></span><h1>HealthLens AI 2.2</h1></div>
<p class="hl-desc">Explainable bilingual symptom-language analysis and contextual health education.<br> Análisis explicable bilingüe y recursos educativos de salud.</p>
<div class="hl-metrics"><span>3 AI models / modelos</span><span>7 text topics / categorías</span><span>EN + ES</span><span>168 synthetic examples / ejemplos</span></div>
</header>"""

READY = "## Ready to analyze / Listo para analizar\nChoose a model and enter a fictional scenario to explore the result. / Elige un modelo e introduce un caso ficticio."
CARE_READY = "### Contextual care resources / Recursos según el texto\nRelevant educational references and precautions will appear here when available. / Aquí aparecerán referencias educativas y precauciones cuando estén disponibles."

def clear_analysis():
    return "", READY, {}, CARE_READY

def build():
    with gr.Blocks(title='HealthLens AI 2.2',analytics_enabled=False) as demo:
        gr.HTML(HERO, elem_id='hl-hero')
        gr.Markdown(DISCLAIMER, elem_id='hl-disclaimer')
        gr.HTML(EMERGENCY_HTML, elem_id='hl-emergency')
        with gr.Tab('01 · Analyze / Analizar'):
            with gr.Row(elem_id='hl-workspace'):
                with gr.Column(scale=4, min_width=300, elem_classes=['hl-panel']):
                    gr.Markdown("## 01 — Describe a fictional case\nDescribe un caso ficticio en inglés o español.")
                    model=gr.Dropdown(MODELS,value=MODELS[0],label='AI model / Modelo',info='Select a text classification method / Elige un método de clasificación.')
                    text=gr.Textbox(label='Fictional scenario / Escenario ficticio',placeholder='Example / Ejemplo: Me duele el hombro',lines=5,max_length=1000)
                    with gr.Row():
                        button=gr.Button('Analyze / Analizar',variant='primary',elem_id='hl-analyze',scale=3)
                        clear=gr.Button('Clear / Limpiar',variant='secondary',elem_id='hl-clear',scale=1)
                    gr.Examples([['Me duele el hombro'],['My wrist has an itchy patch of red skin'],['Me duele la rodilla al subir escaleras'],['Tengo acidez después de cenar'],['I cannot breathe'],['My favorite movie is funny']],inputs=text,label='Try a fictional example / Prueba un ejemplo ficticio')
                with gr.Column(scale=6, min_width=320, elem_classes=['hl-panel']):
                    gr.Markdown("## 02 — Results & resources / Resultados")
                    out=gr.Markdown(READY,elem_id='hl-result')
                    care=gr.Markdown(CARE_READY,elem_id='hl-care')
                    with gr.Accordion('Technical explanation / Explicación técnica', open=False):
                        details=gr.JSON(label='Transparent output / Explicación')
            button.click(analyze_with_resources,[text,model],[out,details,care])
            text.submit(analyze_with_resources,[text,model],[out,details,care])
            clear.click(clear_analysis,inputs=None,outputs=[text,out,details,care])
        with gr.Tab('02 · Medication education / Medicamentos'):
            with gr.Column(elem_classes=['hl-panel']):
                gr.Markdown(OTC_LIBRARY,elem_id='hl-library')
        with gr.Tab('03 · Evaluation / Evaluación'):
            with gr.Column(elem_classes=['hl-panel'],elem_id='hl-evaluation'):
                gr.Markdown('## Model comparison / Comparación de modelos\n112 training examples · 56 held-out examples · 7 topics · 2 languages. Raw accuracy/F1 exclude the warning/abstention gate; coverage and end-to-end include it. Not clinical validation.')
                display=pd.DataFrame(METRICS).copy()
                for field in ('accuracy','macro_f1','coverage','end_to_end','en','es'):
                    display[field]=display[field].map(lambda value: f"{value:.2%}")
                display=display.rename(columns={'model':'Model','accuracy':'Accuracy','macro_f1':'Macro F1','coverage':'Coverage','end_to_end':'End-to-end','en':'English','es':'Spanish'})
                gr.Dataframe(display,interactive=False)
                gr.Markdown('### Confusion matrix / Matriz de confusión')
                choice=gr.Dropdown(MODELS,value=MODELS[0],label='Confusion matrix model'); plot=gr.Plot(dashboard(MODELS[0])); choice.change(dashboard,choice,plot)
        with gr.Tab('04 · About / Acerca de'):
            with gr.Column(elem_classes=['hl-panel']):
                gr.Markdown('## Responsible AI\nTF-IDF + cosine, logistic regression and Naive Bayes. Synthetic English/Spanish dataset. Explicit warning phrase gate before models; conservative false positives are possible. No patient records, no external model API, no clinical validation. Shared terms explain a nearest example, not LR/NB decision causality. Hosting services may log requests. No personal information.\n\nJosé Miguel Tuozzo Izaguirre · HCC · ITAI 2372')
                gr.Markdown('[Source code & documentation / Código y documentación](https://github.com/jtuozzo1616/HealthLens-AI-Explainable-Symptom-Analysis/tree/main/final-v2)')
        gr.HTML('<footer id="hl-footer">HealthLens AI · José Miguel Tuozzo Izaguirre · Houston Community College<br>Educational prototype · Fictional scenarios only / Solo casos ficticios</footer>')
    return demo

if __name__=='__main__':
    build().launch(server_name=os.getenv('HOST','127.0.0.1'),server_port=int(os.getenv('PORT','7860')),share=False,show_error=False,css=CSS)
