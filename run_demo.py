"""Entirely synthetic smoke test. No manuscript values are reproduced."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from configs import RAW_INPUT_COLUMNS
from bayes_optimization import ThreeObjectiveParetoPipeline, ThreeObjectiveDiscreteBO
import record_data


def main():
    rng=np.random.default_rng(42)
    (ROOT/'data').mkdir(exist_ok=True)
    out=ROOT/'outputs';out.mkdir(exist_ok=True)
    elements=RAW_INPUT_COLUMNS[:-4]
    def inputs(n):
        d=pd.DataFrame(0.,index=range(n),columns=RAW_INPUT_COLUMNS)
        for c,lo,hi in [('Cr',14,19),('Cu',.5,3),('Mo',0,1.5),('Nb',0,.2),('Si',0,.6)]:d[c]=rng.uniform(lo,hi,n)
        d['Fe']=100-d[elements].sum(axis=1)
        d['Annealing_TEMP']=rng.choice([900,950,1000],n)
        d['Annealing_TIME']=rng.choice([5,10,30],n)
        d['Aging_TEMP']=rng.choice([600,650,700],n)
        d['Aging_TIME']=rng.choice([10,30,60],n)
        return d
    data=inputs(60)
    data['TS']=400+35*data.Cu+10*data.Mo+rng.normal(0,8,len(data))
    data['YS']=data.TS-70
    data['EL']=25-2*data.Cu+rng.normal(0,.5,len(data))
    data['IP']=20+4*data.Mo+rng.normal(0,.5,len(data))
    data['JS']=1.6-.01*data.Cr+rng.normal(0,.002,len(data))
    data['Hc']=100+20*data.Cu
    # Invented descriptor placeholders: not measured or reference property data.
    dh=pd.DataFrame(rng.uniform(-3,0,(19,19)),index=elements,columns=elements)
    dh=(dh+dh.T)/2;np.fill_diagonal(dh.values,0);dh.index.name='H'
    properties=pd.DataFrame(np.array([rng.uniform(a,b,19) for a,b in
       [(1,1.5),(4,9),(1.5,2.5),(15,30),(3000,9000),(20,80),(1000,1800),(50,250),(10,60)]]),columns=elements)
    properties.insert(0,'property',['SYNTHETIC_'+str(i) for i in range(9)])
    workbook=ROOT/'data'/'synthetic_demo.xlsx'
    with pd.ExcelWriter(workbook) as writer:
        data[RAW_INPUT_COLUMNS+['YS','TS','EL']].to_excel(writer,sheet_name='YS_TS_EL',index=False)
        data[RAW_INPUT_COLUMNS+['IP']].to_excel(writer,sheet_name='IP',index=False)
        data[RAW_INPUT_COLUMNS+['JS','Hc']].to_excel(writer,sheet_name='JS',index=False)
        dh.to_excel(writer,sheet_name='deltaH')
        properties.to_excel(writer,sheet_name='Material descriptors',index=False)
    features=['EBE','r','c_mass','homologous_anneal_temp','homologous_aging_temp']
    targets=['TS','IP','JS']
    pipe=ThreeObjectiveParetoPipeline(workbook,workbook,
        target_model_map={t:'RandomForest' for t in targets},
        tree_model_para_map={t:{'RandomForest':{'n_estimators':30,'max_depth':4,'n_jobs':1}} for t in targets},
        manual_feature_map={t:features for t in targets},random_state=42).fit()
    candidates=inputs(80)
    encoded=record_data.record(candidates,pipe.source_data_deltaH,pipe.source_data_R_VEC)
    analysis=pipe.analyze_pareto_encoded(encoded,candidates,targets)
    analysis['pareto_results'].to_csv(out/'SYNTHETIC_pareto_candidates.csv',index=False)
    bo=ThreeObjectiveDiscreteBO(pipe,candidates,encoded,objective_names=targets,random_state=42)
    result=bo.run(init_points=6,batch_size=2,n_batches=2,mc_samples=32,
                  initial_raw_x=candidates.iloc[:6],
                  target_objectives={'TS':1000.,'IP':100.,'JS':2.})
    result['history'].to_csv(out/'SYNTHETIC_bo_history.csv',index=False)
    result['selected_candidates'].to_csv(out/'SYNTHETIC_selected_candidates.csv',index=False)
    assert len(result['selected_candidates'])==10
    assert result['selected_indices'][:6]==list(range(6))
    assert not result['history']['target_achieved'].any()
    report={'status':'PASS','data':'fully synthetic','manuscript_numerical_reproduction':False,
            'training_rows':60,'virtual_candidates':80,'selected_virtual_candidates':10,
            'pareto_count':int(analysis['pareto_count'])}
    (out/'smoke_test.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
