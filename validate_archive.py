"""Regression checks use only synthetic records, never experimental data."""
from pathlib import Path
import ast
import json
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import record_data
from paper_settings import build_paper_pipeline,build_paper_feature_ranges,FEATURES
from creatData import generate_heat_treatment,generate_alloy_combinations,VARIABLE_STEP_MAP
from feature_engineering import build_engineered_dataset


def main():
    for p in ROOT.glob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'))
    assert VARIABLE_STEP_MAP['Nb']==VARIABLE_STEP_MAP['Cu']==.01
    filled=record_data.align_raw_input_columns(pd.DataFrame({'O':[np.nan,0.],
        'N':[np.nan,0.],'S':[np.nan,0.],'P':[np.nan,0.],'C':[np.nan,0.]}))
    assert filled.loc[0,'O']==.0005
    assert all(filled.loc[0,c]==.005 for c in ['N','S','P'])
    assert filled.loc[0,'C']==filled.loc[1,'O']==0.
    book=ROOT/'data'/'synthetic_demo.xlsx'
    dh,props=record_data.load_descriptor_tables(book)
    ref=record_data.align_raw_input_columns(pd.DataFrame([{
        'Cr':14.,'Cu':1.3,'Mo':1.3,'Nb':.12,'C':.016,
        'Annealing_TEMP':950.,'Annealing_TIME':5.,'Aging_TEMP':650.,'Aging_TIME':30.}]))
    ref['Fe']=100-ref[record_data.DEFAULT_ELEMENT_COLUMNS].sum(axis=1)
    encoded=record_data.record(ref,dh,props)
    assert encoded.shape==(1,30)
    assert np.isclose(encoded.loc[0,'recrulinity'],1.)
    assert np.isclose(encoded.loc[0,'recrystallization_fraction'],1.)
    temp=923.15;d=7.8e-5*np.exp(-365000/(8.314*temp))
    delta=1.3-.15*np.exp(-35000/(8.314*temp))
    t=95*(5e-9)**2/(2*d*delta)
    assert np.isclose(encoded.loc[0,'Precipitation_rate'],1800/t,rtol=1e-10,atol=0)
    pipe=build_paper_pipeline(book,all_properties=True).fit()
    assert all(pipe.selected_columns[t]==cols for t,cols in FEATURES.items())
    assert np.isfinite(pipe.predict_from_raw(ref)[list(FEATURES)].to_numpy()).all()
    ranges=build_paper_feature_ranges()
    assert len(ranges['Nb_feature'])==21 and len(ranges['Cu_feature'])==321
    assert len(generate_heat_treatment(ranges))==500
    optional=['Si','Ni','Mn','Mo','V','Nb','Zr']
    counts=[int((ranges[f'{n}_feature']>0).sum()) for n in optional]
    grid_count=len(ranges['Cr_feature'])*len(ranges['Cu_feature'])*(1+sum(counts)+sum(
        a*b for i,a in enumerate(counts) for b in counts[i+1:]))
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)/'virtual.csv'
        generate_alloy_combinations(output_file=dest,target=128,batch=128,seed=42,feature_ranges=ranges)
        frame=pd.read_csv(dest)
        assert (frame[optional].gt(0).sum(axis=1)<=2).all()
        assert np.allclose(frame[record_data.DEFAULT_ELEMENT_COLUMNS].sum(axis=1),100.)
        raw=pd.read_excel(book,sheet_name='YS_TS_EL');raw.loc[0,'YS']=np.nan
        raw.loc[1,'O']=np.nan
        missing=Path(tmp)/'missing.xlsx';raw.to_excel(missing,sheet_name='YS_TS_EL',index=False)
        ys=build_engineered_dataset(missing,'YS_TS_EL',('raw_columns',),'YS',dh,props)
        ts=build_engineered_dataset(missing,'YS_TS_EL',('raw_columns',),'TS',dh,props)
        assert len(ys['y_raw'])==59 and len(ts['y_raw'])==60
        assert ts['x_raw'].loc[1,'O']==.0005
    report={'status':'PASS','experimental_data_used':False,'encoded_features':30,
            'six_model_configurations':'PASS','Nb_step':.01,'Cu_step':.01,
            'missing_values_and_target_deletion':'PASS','precipitation_units':'PASS',
            'unique_composition_grid_count':grid_count,
            'manuscript_stated_count':5319666,'count_agreement':grid_count==5319666}
    (ROOT/'outputs'/'archive_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
