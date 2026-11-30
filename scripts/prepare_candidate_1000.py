"""Convert the isolated 1,000-mission candidate file into plan-conditioned splits."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

from backend.generation.validation import validate_generated_quest
from backend.hybrid.combinatorial_planner import _agreement_error
from scripts.build_plan_pairs import OUTPUT_FIELDS, answer_for, no_answer_leak, plan_slots, prompt_for

SOURCE=ROOT/'dataset/dataset_candidato_1000_missoes.txt'
DEFAULT_OUT=ROOT/'artifacts/etapa33/candidate_1000_pairs'


def norm(value: str) -> str:
    text=unicodedata.normalize('NFD',str(value).casefold())
    text=''.join(ch for ch in text if unicodedata.category(ch)!='Mn')
    return ' '.join(re.findall(r'[a-z0-9]+',text))


def parse_source(path: Path) -> list[dict]:
    text=path.read_text(encoding='utf-8-sig')
    blocks=[part.strip()+'\n' for part in re.split(r'(?m)^\[FIM\]\s*$',text) if part.strip()]
    if not blocks: raise ValueError('Nenhum registro [FIM] encontrado')
    rows=[]
    for index,block in enumerate(blocks):
        result=validate_generated_quest(block+'[FIM]')
        if not result['valid']:
            raise ValueError(f'Registro {index+1} inválido: {result.get("errors")}')
        fields=result['fields']
        title_words=fields['TITULO'].split()
        family=title_words[0].casefold() if title_words else f'row-{index}'
        rows.append({'index':index,'fields':fields,'family':family})
    return rows


def main() -> int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=SOURCE)
    ap.add_argument('--output-dir',type=Path,default=DEFAULT_OUT)
    ap.add_argument('--seed',type=int,default=330032)
    ap.add_argument('--source-label',default='candidato_1000')
    ap.add_argument('--report-stem',default='etapa33_ingestao_candidato')
    ap.add_argument('--split-mode',choices=('family','stratified'),default='family')
    args=ap.parse_args()
    source=args.source if args.source.is_absolute() else ROOT/args.source
    out=args.output_dir if args.output_dir.is_absolute() else ROOT/args.output_dir
    source=source.resolve();out=out.resolve()
    if ROOT/'dataset' not in source.parents: ap.error('source deve ficar em dataset/')
    if ROOT/'artifacts' not in out.parents: ap.error('output-dir deve ficar em artifacts/')
    if out.exists() and any(out.iterdir()): ap.error('output-dir já contém arquivos; use um diretório novo')
    rows=parse_source(source)
    rng=random.Random(args.seed)
    row_split={}; split_groups=defaultdict(set)
    if args.split_mode=='family':
        groups=sorted({row['family'] for row in rows});rng.shuffle(groups)
        n_train=max(1,round(len(groups)*.8));n_val=max(1,round(len(groups)*.1))
        split_groups={'train':set(groups[:n_train]),'validation':set(groups[n_train:n_train+n_val]),
                      'test':set(groups[n_train+n_val:])}
        if not split_groups['test']: raise ValueError('Não há famílias suficientes para manter teste separado')
        row_split={row['index']:next(name for name,items in split_groups.items() if row['family'] in items) for row in rows}
    else:
        strata=defaultdict(list)
        for row in rows:
            f=row['fields'];key=f['TEMA']
            strata[key].append(row)
        for key,items in sorted(strata.items()):
            rng.shuffle(items);n=len(items)
            if n>=3:
                n_val=max(1,round(n*.1));n_test=max(1,round(n*.1))
            elif n==2:
                n_val,n_test=(1,0) if rng.random()<.5 else (0,1)
            else:n_val=n_test=0
            split_groups.setdefault('train',set());split_groups.setdefault('validation',set());split_groups.setdefault('test',set())
            split_groups['train'].add(key)
            if n_val:split_groups['validation'].add(key)
            if n_test:split_groups['test'].add(key)
            for row in items[:n-n_val-n_test]:row_split[row['index']]='train'
            offset=n-n_val-n_test
            for row in items[offset:offset+n_val]:row_split[row['index']]='validation'
            for row in items[offset+n_val:]:row_split[row['index']]='test'
    splits={name:[] for name in ('train','validation','test')};rejections=Counter()
    full_hashes=set()
    for row in rows:
        f=row['fields'];family=row['family']
        split=row_split[row['index']]
        slots=plan_slots(f)
        request={'theme':f['TEMA'],'mission_type':f['TIPO'],'difficulty':f['DIFICULDADE']}
        prompt=prompt_for({'TEMA':f['TEMA'],'DIFICULDADE':f['DIFICULDADE'],'TIPO':f['TIPO']},'candidato_1000',slots)
        if not no_answer_leak(prompt,f): raise ValueError(f'Frase alvo vazou no prompt: registro {row["index"]+1}')
        target=answer_for(f)
        full='|'.join(norm(f[k]) for k in ('TEMA','DIFICULDADE','TIPO',*OUTPUT_FIELDS))
        if full in full_hashes: rejections['exact_duplicate']+=1;continue
        full_hashes.add(full)
        signature='|'.join([request['theme'],request['mission_type'],request['difficulty'],
                            *[slots[key] for key in sorted(slots)]])
        signature=norm(signature)
        record={'source':args.source_label,'source_record':f"{args.source_label}:{row['index']+1:04d}",
          'family':f"title_template:{family}",'split':split,'theme':f['TEMA'],'difficulty':f['DIFICULDADE'],
          'mission_type':f['TIPO'],'slots':slots,'prompt':prompt,'training_prompt':prompt,'target':target,
          'fields':{tag:f[tag] for tag in OUTPUT_FIELDS},'plan_signature':hashlib.sha256(signature.encode()).hexdigest(),
          'input_tokens':None,'target_tokens':None,'agreement_flag':bool(_agreement_error(' '.join(f[k] for k in ('TITULO','CONTEXTO','OBJETIVO','OBSTACULO','RECOMPENSA')))),
          'complete_mission_hardcoded':False}
        splits[split].append(record)
    # Drop every repeated compact plan that would cross any split boundary.
    sig_splits=defaultdict(set)
    for split,items in splits.items():
        for row in items:sig_splits[row['plan_signature']].add(split)
    crossing={sig for sig,names in sig_splits.items() if len(names)>1}
    for split,items in splits.items():
        old=len(items);splits[split]=[r for r in items if r['plan_signature'] not in crossing]
        rejections[f'{split}_plan_overlap_removed']=old-len(splits[split])
    out.mkdir(parents=True,exist_ok=True)
    for name,items in splits.items():
        (out/f'{name}.jsonl').write_text(''.join(json.dumps(item,ensure_ascii=False)+'\n' for item in items),encoding='utf-8')
    overlap={}
    sigs={k:{r['plan_signature'] for r in v} for k,v in splits.items()}
    fams={k:{r['family'] for r in v} for k,v in splits.items()}
    for a,b in (('train','validation'),('train','test'),('validation','test')):
        overlap[f'{a}_{b}']={'plan_signatures':len(sigs[a]&sigs[b]),'template_families':len(fams[a]&fams[b])}
    metrics={'source':str(source.relative_to(ROOT)),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
      'seed':args.seed,'records_in_source':len(rows),'valid_format_records':len(rows),
      'counts_by_split':{k:len(v) for k,v in splits.items()},
      'split_mode':args.split_mode,'split_groups_by_split':{k:sorted(v) for k,v in split_groups.items()},
      'title_prefix_families_by_split':{k:sorted({r['family'] for r in v}) for k,v in splits.items()},
      'counts_by_theme_type_difficulty':{k:{'|'.join(combo):n for combo,n in Counter((r['theme'],r['mission_type'],r['difficulty']) for r in v).items()} for k,v in splits.items()},
      'agreements_flagged_by_existing_heuristic':sum(r['agreement_flag'] for items in splits.values() for r in items),
      'counts_by_source_and_split':{k:dict(Counter(r['source'] for r in v)) for k,v in splits.items()},
      'overlap':overlap,'rejected':dict(rejections),'reserved_candidate_test_opened':False,
      'training_uses_only_train_jsonl':True,'validation_is_candidate_generated_data_not_human_reference':True,
      'never_opens_authored_project_test':True,'output_dir':str(out.relative_to(ROOT)),
      'warning':'The existing agreement heuristic is not a full grammar grader; flagged records are retained and reported. Human review is still needed.'}
    (out/'manifest.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.report_stem): ap.error('report-stem inválido')
    report=ROOT/f'reports/{args.report_stem}.json';report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/f'reports/{args.report_stem}.md').write_text(f'# Ingestão isolada: {source.name}\n\nOs registros foram divididos por prefixo do título para separar famílias de template. O teste candidato permanece fora do treinador; os 50 testes autorais do projeto também não foram abertos.\n\n```json\n'+json.dumps(metrics,ensure_ascii=False,indent=2)+'\n```\n',encoding='utf-8')
    print(json.dumps(metrics,ensure_ascii=True,indent=2))
    return 0

if __name__=='__main__': raise SystemExit(main())
