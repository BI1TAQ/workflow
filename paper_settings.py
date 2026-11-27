"""Manuscript configuration; Nb/Cu steps overridden to 0.01 by the author.

Raw composition uses wt.%, temperature degrees Celsius, and duration minutes.
This configuration does not establish historical numerical reproduction.
"""
from bayes_optimization import ThreeObjectiveParetoPipeline
from creatData import (build_numeric_grid, FIXED_ZERO_ELEMENT_NAMES,
                      ANNEALING_TEMP_VALUES, ANNEALING_TIME_VALUES,
                      AGING_TEMP_VALUES, AGING_TIME_VALUES)

SEED=42
HEAT_FEATURES=['homologous_anneal_temp','recrulinity','recrystallization_fraction',
               'over_annealing_index','grain_growth_index','homologous_aging_temp',
               'Precipitation_rate','precipitation_fraction','over_aging_index']
ELEMENT_FEATURES={
    'YS':['EBE','deltaS','c_EBE','c_mass','miu_r'],
    'TS':['c_mass','EBE','anum','miu_r','c_EBE'],
    'EL':['EBE','miu_r','c_EBE'],
    'IP':['c_mass','r','deltaH','VEC','YM'],
    'JS':['miu_r','EBE','c_Density','c_mass'],
    'Hc':['miu_r','c_VEC'],
}
FEATURES={t:cols+HEAT_FEATURES for t,cols in ELEMENT_FEATURES.items()}
MODELS={'YS':'GradientBoosting','TS':'XGB','EL':'RandomForest',
        'IP':'XGB','JS':'RandomForest','Hc':'RandomForest'}
XGB_PARAMETERS={
    'TS':dict(n_estimators=100,learning_rate=.03,max_depth=4,min_child_weight=.1,
              gamma=.1,subsample=.8,colsample_bytree=.9,reg_alpha=.1,reg_lambda=1.,
              objective='reg:squarederror',eval_metric='rmse',random_state=42,n_jobs=1),
    'IP':dict(n_estimators=300,learning_rate=.05,max_depth=3,min_child_weight=1,
              gamma=0.,subsample=.8,colsample_bytree=.8,reg_alpha=0.,reg_lambda=1.,
              objective='reg:squarederror',eval_metric='rmse',random_state=42,n_jobs=1),
}
TREE_PARAMETERS={
    'YS':{'GradientBoosting':dict(n_estimators=300,learning_rate=.05,max_depth=3,
                                subsample=.8,random_state=42)},
    'EL':{'RandomForest':dict(n_estimators=300,max_depth=3,min_samples_split=2,
                            min_samples_leaf=1,max_features='sqrt',random_state=42,n_jobs=-1)},
    'JS':{'RandomForest':dict(n_estimators=500,max_depth=4,min_samples_split=2,
                            min_samples_leaf=1,max_features=.3,random_state=42,n_jobs=-1)},
    'Hc':{'RandomForest':dict(n_estimators=300,max_depth=3,min_samples_split=2,
                            min_samples_leaf=1,max_features='sqrt',random_state=42,n_jobs=-1)},
}
BO_OBJECTIVES=['TS','IP','JS']
BO_TARGETS={'TS':600.,'IP':30.,'JS':1.4}
VALIDATION_TARGETS={'TS_min':600.,'EL_min':20.,'IP_min':30.,'JS_min':1.4,'Hc_max':200.}
BO_RUN=dict(init_points=12,batch_size=3,mc_samples=128,
            acquisition_name='qEHVI',stop_on_target=False)
ITERATIONS={'constrained':8,'approximately_unconstrained':20}
COMPOSITION_BOUNDS={
    'Cr':(14.57,20.,.1),'Nb':(0.,.2,.01),'Si':(0.,1.7,.1),'Ni':(0.,3.,.1),
    'Cu':(0.,3.2,.01),'Mo':(0.,1.58,.1),'Mn':(0.,.91,.1),
    'Zr':(0.,.2,.1),'V':(0.,.148,.1),
}


def build_paper_feature_ranges():
    ranges={f'{name}_feature':build_numeric_grid(*bounds)
            for name,bounds in COMPOSITION_BOUNDS.items()}
    ranges.update({f'{name}_feature':0. for name in FIXED_ZERO_ELEMENT_NAMES})
    ranges.update(Annealing_TEMP_feature=ANNEALING_TEMP_VALUES,
                  Annealing_TIME_feature=ANNEALING_TIME_VALUES,
                  Aging_TEMP_feature=AGING_TEMP_VALUES,Aging_TIME_feature=AGING_TIME_VALUES)
    return ranges


def build_paper_pipeline(workbook,descriptor_workbook=None,all_properties=False):
    targets=list(MODELS) if all_properties else BO_OBJECTIVES
    return ThreeObjectiveParetoPipeline(
        workbook,workbook if descriptor_workbook is None else descriptor_workbook,
        target_model_map={t:MODELS[t] for t in targets},
        manual_feature_map={t:FEATURES[t] for t in targets},
        xgb_para_map=XGB_PARAMETERS,tree_model_para_map=TREE_PARAMETERS,
        cv_splits=5,random_state=SEED)
