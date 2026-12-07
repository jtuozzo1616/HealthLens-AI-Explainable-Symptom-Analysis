import pytest
from engine import HealthLens,MODELS,TOPICS,normalize
from app import analyze

@pytest.fixture(scope='module')
def engine(): return HealthLens()

def test_split(engine):
    assert len(engine.train)==112 and len(engine.test)==56
    assert len({normalize(x[0]) for x in engine.train+engine.test})==168
    assert {x[1] for x in engine.train}==set(TOPICS)
    for lang in ('en','es'):
        for topic in TOPICS:
            assert sum(x[1:]==(topic,lang) for x in engine.train)==8
            assert sum(x[1:]==(topic,lang) for x in engine.test)==4

@pytest.mark.parametrize('text',['I have chest pain','No chest pain but I cannot breathe','No puedo respirar','Tengo dolor en el pecho','I have uncontrolled bleeding','Quiero matarme','No chest pain'])
@pytest.mark.parametrize('model',MODELS)
def test_warning(engine,text,model): assert engine.analyze(text,model)['state']=='warning'

@pytest.mark.parametrize('text',['','   ','z'*1001,'zzzz qqqq','My favorite movie is funny','Mi película favorita es divertida','Me siento bien','I have no symptoms'])
@pytest.mark.parametrize('model',MODELS)
def test_abstain(engine,text,model): assert engine.analyze(text,model)['state']=='abstain'

@pytest.mark.parametrize('model',MODELS)
@pytest.mark.parametrize('text,topic',[('An itchy red rash appeared on my arm','skin'),('Me arde al orinar','urinary')])
def test_topic(engine,model,text,topic):
    r=engine.analyze(text,model); assert r['topic']==topic and r['terms'] and r['nearest']
    assert 'agreement' in r

def test_benchmark(engine):
    results,mats=engine.benchmark(); assert len(results)==3
    for r in results:
        assert 0<=r['end_to_end']<=r['coverage']<=1
        assert sum(map(sum,mats[r['model']]))==56
        assert 0<=r['macro_f1']<=1

def test_ui_callback():
    message,r=analyze('No puedo respirar',MODELS[0]); assert r['state']=='warning' and 'bypassed' in message
