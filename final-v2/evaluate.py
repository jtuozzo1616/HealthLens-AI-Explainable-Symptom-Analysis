import json
from engine import HealthLens
if __name__=='__main__':
    model=HealthLens(); metrics,matrices=model.benchmark()
    print(json.dumps({'train':len(model.train),'test':len(model.test),'metrics':metrics,'confusion_matrices':matrices},indent=2))
