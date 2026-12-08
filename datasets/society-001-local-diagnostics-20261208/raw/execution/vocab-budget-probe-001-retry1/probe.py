import hashlib, json, os, resource, shutil, subprocess, sys, time
from pathlib import Path

ROOT=Path('/workspace/scratch/8ead72231a23/neurounner')
OUT=Path('/workspace/scratch/8ead72231a23/vocab-budget-probe-001-retry1')
CACHE=Path('/workspace/scratch/8ead72231a23/model-cache')
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts'))
from society.cognition import build_prompt
from society.world import World
from society.inference import _load_env, _verify_runtime, host_info, sha256_file
from society_inference_benchmark import SOURCES, write_json, canon

OUT.mkdir(exist_ok=False)
sources={name:sha256_file(ROOT/name) for name in SOURCES}
plan={'schema':'society-vocabulary-budget-probe-plan-v1','classification':'TOKENIZER_ONLY_NO_MODEL_GENERATIONS',
      'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'world_seed':7101,
      'populations':[4,8,16],'history_rounds':8,'history_policy':'literal_wait_script_v1',
      'history_is_model_generated':False,'profiles':['minimal','episodic','situated'],
      'models':['lfm','sprocket'],'prompt_style':'compact_v2','memory_projection':'compact_v1','max_memories':4,
      'budgets':{'lfm':3072,'sprocket':1850},'model_generations_planned':0,'resident_servers_planned':0,'parent_interrupted_attempt':'vocab-budget-probe-001',
      'tokenizer_route':'pinned llama-tokenize CLI, vocab_only=true in pinned tools/tokenize/tokenize.cpp',
      'tokenizer_args':['--ids','--stdin','--no-escape','--offline'],'conformance':'Rendered two-role prompt and exact token-ID list must match first archived native reply per family before any capacity measurement.',
      'source_sha256':sources,'diagnostic_source_sha256':sha256_file(Path(__file__)),'host':host_info()}
write_json(OUT/'plan.json',plan)
shutil.copyfile(__file__,OUT/'probe.py')
for name in SOURCES:
 d=OUT/'source'/name;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,d)
pins=_load_env(ROOT/'config/pins.env');paths=_load_env(CACHE/'paths.env')
tokenizer=Path(paths['LLAMA_SERVER']).with_name('llama-tokenize')
runtime=_verify_runtime(CACHE/'downloads'/pins['LLAMA_ARCHIVE'],tokenizer,pins['LLAMA_SHA256'])
write_json(OUT/'runtime.json',runtime)
models={model:Path(paths[model.upper()+'_MODEL']) for model in plan['models']}
for model,path in models.items():
 if sha256_file(path)!=pins[model.upper()+'_SHA256']:raise ValueError('model checksum mismatch')
write_json(OUT/'model-hashes.json',{model:{'sha256':pins[model.upper()+'_SHA256'],'bytes':path.stat().st_size} for model,path in models.items()})
cache={};call_index=0
raw=(OUT/'native-tokenization.jsonl').open('x',encoding='utf-8')
def render(model,messages):
 assert [m['role'] for m in messages]==['system','user']
 if model=='lfm':return ''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in messages)+'<|im_start|>assistant\n'
 return ''.join('<|'+m['role']+'|>'+m['content']+'<|end|>' for m in messages)+'<|assistant|>'
def prepare(model,messages):
 global call_index
 prompt=render(model,messages);key=hashlib.sha256((model+'\x00'+prompt).encode()).hexdigest()
 if key in cache:return cache[key]
 call_index+=1
 command=[str(tokenizer),'-m',str(models[model]),'--ids','--stdin','--no-escape','--offline']
 start=time.perf_counter()
 process=subprocess.run(command,input=prompt,capture_output=True,text=True,timeout=20)
 row={'call_index':call_index,'model_id':model,'command':command,'messages':messages,'rendered_prompt':prompt,
      'stdout':process.stdout,'stderr':process.stderr,'returncode':process.returncode,
      'wall_seconds':time.perf_counter()-start,'prompt_key':key,'model_generations':0,
      'max_child_rss_bytes_so_far':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024}
 raw.write(canon(row)+'\n');raw.flush();os.fsync(raw.fileno())
 if process.returncode:raise RuntimeError('vocabulary tokenizer failed: '+str(process.returncode))
 ids=json.loads(process.stdout)
 if not isinstance(ids,list) or any(type(i)is not int for i in ids):raise ValueError('malformed token list')
 result={'token_ids':ids,'prompt_tokens':len(ids),'native_call_index':call_index,'rendered_prompt':prompt}
 cache[key]=result
 return result

conformance=[]
for model in plan['models']:
 directory=ROOT/f'datasets/society-001-48123859791-{model}/raw/runs/hosted-pilot2-{model}-free-minimal-s104729'
 event_path=next(directory.glob('events-*.jsonl'))
 event=json.loads(event_path.open().readline())
 generation=event['generation'];messages=generation['request']['messages']
 receipt=prepare(model,messages)
 row={'model_id':model,'source_event_path':str(event_path.relative_to(ROOT)),
      'source_event_file_sha256':sha256_file(event_path),'record_sha256':event['record_sha256'],
      'rendered_prompt_matches_native_server':receipt['rendered_prompt']==generation['rendered_prompt'],
      'all_token_ids_match_native_server':receipt['token_ids']==generation['prompt_token_ids'],
      'token_count':receipt['prompt_tokens'],'native_cli_call_index':receipt['native_call_index']}
 conformance.append(row);write_json(OUT/'conformance.json',conformance);print(json.dumps(row),flush=True)
 if not row['rendered_prompt_matches_native_server'] or not row['all_token_ids_match_native_server']:raise AssertionError('native token route did not conform')

result={'schema':'society-vocabulary-budget-probe-result-v1','complete':False,'groups':{},'model_generations':0,'resident_servers':0}
write_json(OUT/'summary.json',result)
prompts=(OUT/'prompts.jsonl').open('x',encoding='utf-8')
for population in plan['populations']:
 world=World.from_scenario('commons',seed=7101,population=population)
 with (OUT/f'p{population}-scripted-history.jsonl').open('x',encoding='utf-8') as history:
  for _ in range(8):
   for actor in world.agent_ids:history.write(canon({'source_kind':'scripted_control','receipt':world.step(actor,{'action':'wait'},raw_response='{"action":"wait"}')})+'\n')
   for event in world.advance_round():history.write(canon({'source_kind':'environment','receipt':event})+'\n')
 write_json(OUT/f'p{population}-fixture.json',world.snapshot())
 for model in plan['models']:
  for profile in plan['profiles']:
   group=[]
   for actor in world.agent_ids:
    observation=world.observe(actor);memories=world.memory_for(actor)
    row={'population':population,'model_id':model,'profile':profile,'actor_id':actor,'model_generated':False}
    try:
     packet=build_prompt(observation,memories,profile,prompt_style='compact_v2',memory_projection='compact_v1',
                         max_memories=4,max_prompt_chars=14000,max_prompt_tokens=plan['budgets'][model],
                         count_tokens=lambda messages:prepare(model,messages)['prompt_tokens'])
     row['cognition']=packet;row['native_preparation']=prepare(model,packet['messages'])
     group.append({'actor_id':actor,'selected_count':packet['retrieval']['selected_count'],
                   'tokens':packet['retrieval']['prompt_tokens'],'budget_removed_count':len(packet['retrieval']['budget_removed_ids'])})
    except Exception as exc:
     row['error']={'type':type(exc).__name__,'message':str(exc)};group.append({'actor_id':actor,'error':row['error']})
    prompts.write(canon(row)+'\n');prompts.flush()
   result['groups'][f'p{population}-{model}-{profile}']=group;write_json(OUT/'summary.json',result)
   print(json.dumps({'population':population,'model':model,'profile':profile,'results':group}),flush=True)
result['complete']=True;result['native_cli_calls']=call_index
result['max_child_rss_bytes']=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
result['source_hashes_unchanged']=all(sha256_file(ROOT/name)==sha for name,sha in sources.items())
write_json(OUT/'summary.json',result);raw.close();prompts.close()
print(json.dumps({'complete':True,'native_cli_calls':call_index,'max_child_rss_bytes':result['max_child_rss_bytes']}),flush=True)
