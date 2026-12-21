"""Fixed search space; no Public leaderboard enters training or selection."""

MINILM={'model':'sentence-transformers/all-MiniLM-L6-v2','revision':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41','dimension':384,'prefix':'','max_length':256,'learning_rate':2e-5}
BGE={'model':'BAAI/bge-base-en-v1.5','revision':'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a','dimension':768,'prefix':'','max_length':128,'learning_rate':1e-5}
E5={'model':'intfloat/e5-base-v2','revision':'f52bf8ec8c7124536f0efb74aca902b2995e5bcd','dimension':768,'prefix':'query: ','max_length':128,'learning_rate':1e-5}
MPNET={'model':'sentence-transformers/all-mpnet-base-v2','revision':'e8c3b32edf5434bc2275fc9bab85f82640a19130','dimension':768,'prefix':'','max_length':256,'learning_rate':2e-5}
PROFILES={'minilm_all':{**MINILM,'noICLP':False},'minilm_noiclp':{**MINILM,'noICLP':True},
          'bge_noiclp':{**BGE,'noICLP':True},'e5_noiclp':{**E5,'noICLP':True}}
FROZEN={'bge':BGE,'e5':E5,'mpnet':MPNET}
FT_BRANCHES=['ft_'+k for k in PROFILES]
FROZEN_BRANCHES=['frozen_'+k for k in FROZEN]
BRANCHES=['lexical',*FT_BRANCHES,*FROZEN_BRANCHES]
ALPHAS={b:([1.,3.,10.] if b=='lexical' else [.1,1.,10.,100.]) for b in BRANCHES}
KEEPS=[.55,.60,.65,.70]
LOCK='configs/batchrec_v1.lock.json'
OUTPUT='artifacts/batchrec_t4_v1/remote/team_batchrec'
TRAINING={'epochs':1,'pair_iterations':10,'batch_size':16,'weight_decay':.01,'warmup_fraction':.1,
          'clip_grad':1.,'mixed_precision':False,'loss':'CosineSimilarityLoss','prediction_batch':32,
          'normalization':'L2','seed_rule':'42000+stageIndex; dev0..3, confirmation4, full5',
          'early_stopping':False,'validation_for_training':False,'max_runtime_seconds':7200}


def recipes():
    result={b:{b:1.} for b in BRANCHES}
    result['all_equal']={b:1/len(BRANCHES) for b in BRANCHES}
    result['ft_equal']={b:1/len(FT_BRANCHES) for b in FT_BRANCHES}
    result['frozen_equal']={b:1/len(FROZEN_BRANCHES) for b in FROZEN_BRANCHES}
    sem=FT_BRANCHES+FROZEN_BRANCHES
    result['semantic_equal']={b:1/len(sem) for b in sem}
    for weight in [.25,.5]:
        result['lexical_ft_'+str(weight)]={'lexical':weight,**{b:(1-weight)/len(FT_BRANCHES) for b in FT_BRANCHES}}
    result['baseline50']={'lexical':.5,'ft_minilm_all':.5}
    result['noiclp_ft_equal']={b:1/3 for b in FT_BRANCHES if b!='ft_minilm_all'}
    return result
