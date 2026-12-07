"""Synthetic bilingual NLP demonstration. Never use for clinical decisions."""
from pathlib import Path
import re
import unicodedata
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
MODELS = ('Cosine retrieval', 'Logistic regression', 'Multinomial NB')
TOPICS = ('digestive','eye_nose','headache','musculoskeletal','respiratory','skin','urinary')
LABELS = dict(zip(TOPICS, ['Digestive / Digestivo','Eye & nose / Ojos y nariz','Head pain / Dolor de cabeza','Muscles & joints / Músculos y articulaciones','Respiratory / Respiratorio','Skin / Piel','Urinary / Urinario']))
WARNING = r'\b(?:chest pain|cannot breathe|can t breathe|trouble breathing|difficulty breathing|uncontrolled bleeding|want to kill myself|dolor de pecho|dolor en el pecho|no puedo respirar|dificultad para respirar|sangrado incontrolable|quiero matarme)\b'
COMMON = set('i my me have has had a an the is are was were it its in on at to of for with and or but when after before near around during as from up out very often feel feels get gets there this that these those tengo tiene me mi mis el la los las un una unos unas de del al a en por para con y o pero cuando despues antes cerca durante como desde muy siento siente hay es son se que'.split())
UNKNOWN = r'\b(?:no symptoms|feel fine|sin sintomas|me siento bien|no tengo sintomas)\b'

def normalize(text):
    text = unicodedata.normalize('NFKD', text.lower())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+', ' ', text).strip()

def load_data():
    train, test = [], []
    for line in (ROOT/'data/corpus.tsv').read_text(encoding='utf-8').splitlines():
        lang, topic, a, b = line.split('\t')
        train.extend((s,topic,lang) for s in a.split('|'))
        test.extend((s,topic,lang) for s in b.split('|'))
    assert not {normalize(x[0]) for x in train} & {normalize(x[0]) for x in test}
    return train,test

class HealthLens:
    def __init__(self):
        self.train,self.test = load_data()
        self.y = np.array([x[1] for x in self.train])
        self.v = TfidfVectorizer(preprocessor=normalize, ngram_range=(1,2), sublinear_tf=True)
        self.X = self.v.fit_transform([x[0] for x in self.train])
        self.models = {'Logistic regression': LogisticRegression(max_iter=1000,random_state=42).fit(self.X,self.y),'Multinomial NB': MultinomialNB(alpha=.5).fit(self.X,self.y)}
        self.features = self.v.get_feature_names_out()

    def raw_predictions(self, text):
        q = self.v.transform([text]); similarities = cosine_similarity(q,self.X)[0]
        nearest = int(np.argmax(similarities))
        predictions = {MODELS[0]: str(self.y[nearest])}
        predictions.update({name:str(model.predict(q)[0]) for name,model in self.models.items()})
        return q, similarities, nearest, predictions

    def analyze(self,text,model=MODELS[0]):
        text = text or ''
        if not text.strip() or len(text)>1000:
            return {'state':'abstain','reason':'Empty or oversized input / Entrada vacía o demasiado larga'}
        normalized = normalize(text)
        # Conservative literal check: even quoted or negated phrases are flagged.
        hit = re.search(WARNING,normalized)
        if hit:
            return {'state':'warning','reason':'Explicit warning phrase / Frase de alerta: '+hit.group(0)}
        if re.search(UNKNOWN,normalized):
            return {'state':'abstain','reason':'No-symptom phrase / Frase sin síntomas'}
        q,s,i,pred = self.raw_predictions(text)
        content = set(normalized.split()) - COMMON
        known = set(self.v.vocabulary_)
        if s[i]<.20 or not content.intersection(known):
            return {'state':'abstain','reason':'Insufficient lexical similarity / Similitud insuficiente','similarity':round(float(s[i]),3)}
        topic=pred[model]; candidates=np.flatnonzero(self.y==topic)
        j=int(candidates[np.argmax(s[candidates])])
        overlap=q.multiply(self.X[j]); ids=overlap.indices
        terms=sorted(ids,key=lambda k:float(overlap[0,k]),reverse=True)[:8]
        return {'state':'topic','topic':topic,'label':LABELS[topic],'model':model,'similarity':round(float(s[j]),3),'nearest':self.train[j][0],'terms':[str(self.features[k]) for k in terms],'agreement':pred,'reason':'Closest example within predicted topic; shared features are illustrative, not causal.'}

    def benchmark(self):
        truth=[r[1] for r in self.test]; langs=[r[2] for r in self.test]
        results=[]; matrices={}
        for name in MODELS:
            preds=[self.raw_predictions(r[0])[3][name] for r in self.test]
            accepted=[self.analyze(r[0],name).get('topic') for r in self.test]
            row={'model':name,'accuracy':round(accuracy_score(truth,preds),4),'macro_f1':round(f1_score(truth,preds,average='macro'),4),'coverage':round(sum(p is not None for p in accepted)/len(truth),4),'end_to_end':round(sum(a==b for a,b in zip(truth,accepted))/len(truth),4)}
            for lang in ('en','es'):
                ix=[i for i,l in enumerate(langs) if l==lang]
                row[lang]=round(accuracy_score([truth[i] for i in ix],[preds[i] for i in ix]),4)
            results.append(row); matrices[name]=confusion_matrix(truth,preds,labels=TOPICS).tolist()
        return results,matrices
