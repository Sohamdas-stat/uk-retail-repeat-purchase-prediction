"""Shared, threshold-explicit metrics for the educational retail notebooks."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, roc_auc_score, brier_score_loss, log_loss)

PREDICTORS = ['log2_spend', 'log2_products', 'weekend']
THRESHOLD = 0.5


def score_binary(y, probability, threshold=THRESHOLD):
    y = np.asarray(y, dtype=int)
    p = np.asarray(probability, dtype=float)
    assert y.shape == p.shape and len(y) > 0
    assert np.isin(y, [0, 1]).all() and np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()
    label = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, label, labels=[0, 1]).ravel()
    return {'N':len(y), 'Returns':int(y.sum()), 'Threshold':threshold,
        'Accuracy':accuracy_score(y, label),
        'Balanced accuracy':balanced_accuracy_score(y, label),
        'Precision':precision_score(y, label, zero_division=0),
        'Recall':recall_score(y, label, zero_division=0),
        'F1':f1_score(y, label, zero_division=0),
        'Specificity':tn/(tn+fp) if tn+fp else np.nan,
        'ROC AUC':roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        'Brier':brier_score_loss(y, p), 'Log loss':log_loss(y, p, labels=[0, 1]),
        'TN':int(tn), 'FP':int(fp), 'FN':int(fn), 'TP':int(tp)}


def temporal_validation(frame, horizon=90, fraction=.2, min_train=30, min_val=15):
    options = []
    for day in sorted(frame.first_day.unique()):
        day = pd.Timestamp(day)
        fit = frame.loc[frame.first_day + pd.Timedelta(days=horizon) < day]
        val = frame.loc[frame.first_day >= day]
        if len(fit)<min_train or len(val)<min_val: continue
        if fit.repeat90.nunique()<2 or val.repeat90.nunique()<2: continue
        options.append((abs(len(val)/len(frame)-fraction), day, fit, val))
    if not options: return None
    _, day, fit, val = min(options, key=lambda x:(x[0], x[1]))
    assert set(fit.customer).isdisjoint(val.customer)
    assert fit.first_day.max()+pd.Timedelta(days=horizon)<val.first_day.min()
    return fit, val, day


def design(frame):
    return np.column_stack([np.ones(len(frame)), frame.log2_spend-7,
                            frame.log2_products-4, frame.weekend])


def add_predictions(records, model, split, frame, p, days, provenance):
    records.append(pd.DataFrame({'Model':model, 'Split':split, 'Days':days,
        'customer':frame.customer.to_numpy(), 'repeat90':frame.repeat90.to_numpy(),
        'probability':np.asarray(p), 'Provenance':provenance}))


def export_predictions(records, destination, stem):
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    predictions = pd.concat(records, ignore_index=True)
    assert not predictions.duplicated(['Model','Split','Days','customer']).any()
    rows = []
    for (model, split, days), part in predictions.groupby(['Model','Split','Days'], sort=False):
        rows.append({'Model':model,'Split':split,'Days':days,
            **score_binary(part.repeat90, part.probability),
            'Provenance':part.Provenance.iloc[0]})
    scores = pd.DataFrame(rows)
    predictions.to_csv(destination/f'{stem}_predictions.csv', index=False)
    scores.to_csv(destination/f'{stem}_metrics.csv', index=False)
    return scores


def frequentist_report(train, test, destination, days=180, seed=2026):
    import statsmodels.api as sm
    from xgboost import XGBClassifier
    records=[]
    inner = temporal_validation(train)
    stages=[('Final training', train, train), ('Test', train, test)]
    if inner:
        fit, val, _=inner
        stages=[('Inner training',fit,fit),('Validation',fit,val)]+stages
    for fit_frame, stages_here in [(train,[s for s in stages if s[0] in ['Final training','Test']])]+(
            [(inner[0],[s for s in stages if s[0] in ['Inner training','Validation']])] if inner else []):
        logistic = sm.Logit(fit_frame.repeat90, sm.add_constant(fit_frame[PREDICTORS],has_constant='add')).fit(disp=False)
        assert logistic.mle_retvals['converged']
        xgb=XGBClassifier(objective='binary:logistic',eval_metric='logloss',n_estimators=100,
            learning_rate=.05,max_depth=2,min_child_weight=5,reg_lambda=1,reg_alpha=0,
            subsample=1,colsample_bytree=1,tree_method='hist',random_state=seed,n_jobs=1)
        xgb.fit(fit_frame[PREDICTORS],fit_frame.repeat90)
        for split, _, frame in stages_here:
            add_predictions(records,'Logistic regression',split,frame,
                logistic.predict(sm.add_constant(frame[PREDICTORS],has_constant='add')),days,'Refit with original fixed specification')
            add_predictions(records,'XGBoost',split,frame,xgb.predict_proba(frame[PREDICTORS])[:,1],days,
                'Refit with original fixed depth 2 and 100 trees')
            add_predictions(records,'Constant baseline',split,frame,
                np.full(len(frame),fit_frame.repeat90.mean()),days,'Fitting-sample return rate')
    return export_predictions(records,destination,'frequentist')


def hierarchical_probability(frame, training_months, sample, weights):
    from scipy.special import expit
    from numpy.polynomial.hermite import hermgauss
    nodes,masses=hermgauss(16)
    A=design(frame); months=frame.first_day.dt.to_period('M').astype(str).to_numpy()
    columns={month:4+i for i,month in enumerate(training_months)}
    result=np.zeros(len(frame))
    for month in np.unique(months):
        mask=months==month
        for start in range(0,len(weights),512):
            b=sample[start:start+512]; w=weights[start:start+512]
            if w.sum()<1e-13:continue
            eta=b[:,:4]@A[mask].T
            if month in columns:
                result[mask]+=w@expit(eta+b[:,columns[month],None])
            else:
                result[mask]+=sum(mass*(w@expit(eta+np.sqrt(2)*node*b[:,-1,None]))
                                  for node,mass in zip(nodes,masses))/np.sqrt(np.pi)
    return result


def bayesian_report(train,test,destination,posterior,predict,integrate_months,month_weights,
                    prior_sd,month_sd=.5,seed=2026,days=180):
    records=[]; diagnostics=[]
    inner=temporal_validation(train)
    fits=[(train,[('Final training',train),('Test',test)])]
    if inner:fits.append((inner[0],[('Inner training',inner[0]),('Validation',inner[1])]))
    for fitting, targets in fits:
        A=design(fitting); y=fitting.repeat90.to_numpy()
        # power 12 matches the original sensitivity calculations at the fixed lookback.
        draw,w=posterior(A,y,np.asarray(prior_sd),power=12,seed=seed)
        rep,rw=posterior(A,y,np.asarray(prior_sd),power=12,seed=seed+1)
        groups=pd.get_dummies(fitting.first_day.dt.to_period('M').astype(str),dtype=float)
        matrix=np.column_stack([A,groups.to_numpy()])
        hd,hlw=integrate_months(80,9,seed+400,matrix,y)
        hw=month_weights(hd,hlw,month_sd)
        check,clw=integrate_months(64,9,seed+800,matrix,y)
        cw=month_weights(check,clw,month_sd)
        for split,frame in targets:
            p=predict(design(frame),draw,w)
            gap=float(np.max(abs(p-predict(design(frame),rep,rw))))
            assert gap<.001
            hp=hierarchical_probability(frame,groups.columns,hd,hw)
            hgap=float(np.max(abs(hp-hierarchical_probability(frame,groups.columns,check,cw))))
            assert hgap<.01
            add_predictions(records,'Bayesian logistic',split,frame,p,days,'Original priors; importance-weighted posterior probabilities')
            add_predictions(records,'Hierarchical Bayesian logistic',split,frame,hp,days,
                'Observed-month effects for fitting data; integrated new-month effects for holdouts')
            diagnostics.append({'Split':split,'Bayesian max probability gap':gap,
                'Hierarchical max probability gap':hgap,'Hierarchical weight ESS':1/(hw@hw)})
    result=export_predictions(records,destination,'bayesian')
    pd.DataFrame(diagnostics).to_csv(Path(destination)/'bayesian_numerical_checks.csv',index=False)
    return result
