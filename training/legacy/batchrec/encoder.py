"""New pretrained MiniLM initialization per partition, official SetFit, new Ridge."""

import hashlib
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from sklearn.linear_model import Ridge

from freshrec.common import write_json
from .design import PROFILES

MODEL='sentence-transformers/all-MiniLM-L6-v2'
REVISION='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
CONFIG={'model':MODEL,'revision':REVISION,'max_length':256,'epochs':1,'pair_iterations':10,'batch_size':16,
        'learning_rate':2e-5,'weight_decay':.01,'warmup_fraction':.1,'clip_grad':1.,'mixed_precision':False,
        'loss':'CosineSimilarityLoss','prediction_batch':32,'normalized_embeddings':True,
        'head':{'alpha':1.,'solver':'cholesky','fit_intercept':True},'head_dtype':'float64',
        'input':'VENUE YEAR: title[SEP]','training_venues':'all includingICLP','validation_for_training':False}


def texts(rows,profile):return [profile["prefix"]+f'{r["venue"].upper()} {r["year"]}: {r["title"]}[SEP]' for r in rows]


def tensor_hash(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        a=tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def pairs(rows,seed):
    y=np.array([int(r['Label']) for r in rows]);groups=np.array([r['group'] for r in rows])
    assert len(rows)==len({r['id'] for r in rows}) and np.isin(y,[1,2,3,4,5]).all()
    rng=np.random.default_rng(seed);left=[];right=[];targets=[]
    for i in range(len(rows)):
        same=np.flatnonzero((y==y[i])&(groups!=groups[i]));different=np.flatnonzero((y!=y[i])&(groups!=groups[i]))
        if not len(same) or not len(different):raise ValueError('Missing eligible pair partners')
        positive=rng.choice(same,10,replace=True);negative=rng.choice(different,10,replace=True)
        for a,b in zip(positive,negative):left.extend([i,i]);right.extend([int(a),int(b)]);targets.extend([1.,0.])
    return np.array(left),np.array(right),np.array(targets,dtype=np.float32)


def train(training,predictions,seed,output,profile_name,device='cuda',smoke_model=None):
    profile=PROFILES[profile_name]
    active={**CONFIG,**profile,'training_venues':'nonICLP' if profile['noICLP'] else 'all'}
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    os.environ.setdefault('WANDB_DISABLED','true')
    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer,losses
    from setfit import SetFitModel,Trainer,TrainingArguments
    from sklearn.linear_model import LogisticRegression
    from transformers import TrainerCallback
    if any('Label' in r for rows in predictions for r in rows):raise ValueError('Prediction labels present')
    if {r['id'] for r in training}&{r['id'] for rows in predictions for r in rows}:raise ValueError('Train/prediction overlap')
    if device!='cuda' and smoke_model is None:raise ValueError('CPU only for technical smoke')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
    if device=='cuda':
        torch.cuda.manual_seed_all(seed);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    rows=[training,*predictions];strings=[texts(batch,profile) for batch in rows];labels=[int(r['Label']) for r in training]
    left,right,target=pairs(training,seed)
    if smoke_model is not None:left,right,target=left[:32],right[:32],target[:32]
    np.savez_compressed(output/'pairs.npz',training_ids=np.array([r['id'] for r in training]),left=left,right=right,target=target)
    kwargs={'device':device,'model_kwargs':{'attn_implementation':'eager'}}
    if smoke_model is None:kwargs['revision']=profile['revision']
    body=SentenceTransformer(str(smoke_model) if smoke_model else profile['model'],**kwargs);body.max_seq_length=profile['max_length']
    before=tensor_hash(body)
    lengths=[]
    for values in strings:
        n=[len(x) for x in body.tokenizer(values,truncation=False,verbose=False)['input_ids']]
        lengths.append({'rows':len(n),'truncated':sum(k>profile['max_length'] for k in n),'mean_tokens':float(np.mean(n))})
    model=SetFitModel(model_body=body,model_head=LogisticRegression(),normalize_embeddings=True)
    dataset=Dataset.from_dict({'sentence_1':[strings[0][i] for i in left],
                              'sentence_2':[strings[0][j] for j in right],'label':target.tolist()})
    class AuditedTrainer(Trainer):
        def get_dataset(self,x,y,args,max_pairs=-1):
            assert x==strings[0] and list(y)==labels
            return dataset,losses.CosineSimilarityLoss(self.model.model_body)
    logs=[]
    class Progress(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kwargs):
            data={k:float(v) for k,v in (logs or {}).items() if isinstance(v,(int,float))};records.append(data)
            print(f'BATCHREC {output.parent.name}/{profile_name} step={state.global_step} {data}',flush=True)
    records=logs
    args=TrainingArguments(output_dir=str(output/'work'),batch_size=16,num_epochs=1,body_learning_rate=profile['learning_rate'],l2_weight=.01,
                           warmup_proportion=.1,max_length=profile['max_length'],loss=losses.CosineSimilarityLoss,use_amp=False,seed=seed,
                           report_to='none',eval_strategy='no',save_strategy='no',load_best_model_at_end=False,
                           logging_steps=200,show_progress_bar=False)
    trainer=AuditedTrainer(model=model,args=args,train_dataset=Dataset.from_dict({'text':strings[0],'label':labels}),callbacks=[Progress()])
    trainer.st_trainer.args.disable_tqdm=True;trainer.st_trainer.args.full_determinism=True
    trainer.st_trainer.args.max_grad_norm=1.;trainer.st_trainer.args.dataloader_num_workers=0
    trainer.train_embeddings(strings[0],labels,args=args)
    assert trainer.st_trainer.state.global_step==math.ceil(len(left)/16) and not hasattr(model.model_head,'classes_')
    body.eval();after=tensor_hash(body);assert after!=before
    body.save(str(output/'encoder'),create_model_card=False)
    vectors=[body.encode(values,batch_size=32,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True) for values in strings]
    head=Ridge(**CONFIG['head']);head.fit(vectors[0].astype(float),(np.array(labels)-1)/4)
    raw=[head.predict(x.astype(float)) for x in vectors[1:]];gains=[np.clip(x,0,1) for x in raw]
    saved={}
    names=['training','validation','test'] if len(predictions)==2 else ['training','test']
    for name,batch,x in zip(names,rows,vectors):saved[name+'_ids']=np.array([r['id'] for r in batch]);saved[name]=x
    np.savez_compressed(output/'embeddings.npz',**saved)
    np.savez_compressed(output/'head.npz',coef=head.coef_,intercept=np.array(head.intercept_))
    for i,batch in enumerate(predictions):np.savez_compressed(output/f'prediction_batch{i}.npz',ids=np.array([r['id'] for r in batch]),raw_gain=raw[i],gain=gains[i])
    write_json(output/'training_logs.json',logs)
    write_json(output/'training_audit.json',{'config':active,'profile_name':profile_name,'seed':seed,'smoke_fixture':smoke_model is not None,
               'training_ids':[r['id'] for r in training],'prediction_ids':[[r['id'] for r in batch] for batch in predictions],
               'encoder_before_sha256':before,'encoder_after_sha256':after,'global_steps':int(trainer.st_trainer.state.global_step),
               'pair_count':len(left),'positive_pairs':int((target==1).sum()),'encoder_fits':1,'ridge_fits':1,'classifier_fits':0,
               'token_lengths':lengths,'text_sha256':[hashlib.sha256('\n'.join(v).encode()).hexdigest() for v in strings],
               'historical_predictions_or_embeddings_read':False,'validation_for_training':False,'prediction_labels_present':False,
               'gpu':torch.cuda.get_device_name(0) if device=='cuda' else 'CPU technical fixture',
               'runtime_seconds':time.perf_counter()-started})
    del trainer,model,body
    if device=='cuda':torch.cuda.empty_cache()
    return gains
